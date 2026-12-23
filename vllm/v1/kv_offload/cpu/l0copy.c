// l0copy: KV offload copies on an immediate command list of our own, in the engine's own Level Zero context.
//
// On a B70 the UR adapter sends every queue's copies in a process through one ring on the copy engine, behind the
// forward's per-step output copies, which wait on compute: a waited offload copy moved once per forward step
// (bench/copy-hol: 2.9 GB/s in 64 MB pieces). A list created here gets a ring of its own and copies at the
// engine's rate while the forward runs (bench/copy-ipc copyhol2: 11.2 GB/s, compute steps unchanged).
//
// The context is the engine's (device memory is only usable in its own context): a tracer, active when the library
// is preloaded with ZE_ENABLE_TRACING_LAYER=1, records the context of device allocations. l0copy_open(ptr) takes
// the device that holds ptr (a KV tensor) and creates a list on its copy-only queue group; each opener (the KV lanes,
// the expert cache) gets a list and events of its own.
//
// Build: gcc -O2 -shared -fPIC -o libl0copy.so l0copy.c -lze_loader (the image: /opt/b70/libl0copy.so)
#include <level_zero/ze_api.h>
#include <level_zero/layers/zel_tracing_api.h>
#include <level_zero/layers/zel_tracing_register_cb.h>
#include <stdint.h>
#include <stdlib.h>

static ze_context_handle_t ctx;  // context of the last device allocation

#define BOUNCE (16u << 20)

struct l0list {
    ze_command_list_handle_t list;
    ze_event_handle_t *events;
    int num_events;
    char *bounce;  // device memory, BOUNCE bytes
};

static void alloc_epilogue(ze_mem_alloc_device_params_t *p, ze_result_t r, void *ud, void **inst)
{
    (void)ud; (void)inst;
    if (r == ZE_RESULT_SUCCESS)
        ctx = *p->phContext;
}

__attribute__((constructor)) static void init(void)
{
    if (!getenv("ZE_ENABLE_TRACING_LAYER") || zeInit(0) != ZE_RESULT_SUCCESS)
        return;
    zel_tracer_desc_t desc = {ZEL_STRUCTURE_TYPE_TRACER_EXP_DESC, NULL, NULL};
    zel_tracer_handle_t t;
    if (zelTracerCreate(&desc, &t) != ZE_RESULT_SUCCESS) return;
    zelTracerMemAllocDeviceRegisterCallback(t, ZEL_REGISTER_EPILOGUE, alloc_epilogue);
    zelTracerSetEnabled(t, 1);
}

// A list on the copy engine of the device holding ptr, and n events, into *out. Returns 0 or an error code.
int l0copy_open(void *ptr, int n, struct l0list **out)
{
    ze_device_handle_t dev;
    ze_command_list_handle_t list;
    ze_event_pool_handle_t pool;
    ze_event_handle_t *events;
    if (!ctx) return 0x100;
    ze_memory_allocation_properties_t ap = {ZE_STRUCTURE_TYPE_MEMORY_ALLOCATION_PROPERTIES, NULL};
    ze_result_t r = zeMemGetAllocProperties(ctx, ptr, &ap, &dev);
    if (r) return 0x200 | r;
    if (ap.type != ZE_MEMORY_TYPE_DEVICE || !dev) return 0x300;
    uint32_t groups = 16;
    ze_command_queue_group_properties_t props[16];
    for (uint32_t i = 0; i < 16; i++)
        props[i] = (ze_command_queue_group_properties_t){ZE_STRUCTURE_TYPE_COMMAND_QUEUE_GROUP_PROPERTIES, NULL};
    if ((r = zeDeviceGetCommandQueueGroupProperties(dev, &groups, props))) return 0x400 | r;
    int ordinal = -1;
    for (uint32_t i = 0; i < groups && ordinal < 0; i++)
        if ((props[i].flags & ZE_COMMAND_QUEUE_GROUP_PROPERTY_FLAG_COPY) &&
            !(props[i].flags & ZE_COMMAND_QUEUE_GROUP_PROPERTY_FLAG_COMPUTE))
            ordinal = (int)i;
    if (ordinal < 0) return 0x500;
    ze_command_queue_desc_t qd = {ZE_STRUCTURE_TYPE_COMMAND_QUEUE_DESC, NULL, (uint32_t)ordinal, 0, 0,
                                  ZE_COMMAND_QUEUE_MODE_ASYNCHRONOUS, ZE_COMMAND_QUEUE_PRIORITY_NORMAL};
    if ((r = zeCommandListCreateImmediate(ctx, dev, &qd, &list))) return 0x600 | r;
    ze_event_pool_desc_t pd = {ZE_STRUCTURE_TYPE_EVENT_POOL_DESC, NULL, ZE_EVENT_POOL_FLAG_HOST_VISIBLE, (uint32_t)n};
    if ((r = zeEventPoolCreate(ctx, &pd, 1, &dev, &pool))) return 0x700 | r;
    if (!(events = calloc((size_t)n, sizeof(*events)))) return 0x800;
    for (int i = 0; i < n; i++) {
        ze_event_desc_t ed = {ZE_STRUCTURE_TYPE_EVENT_DESC, NULL, (uint32_t)i, ZE_EVENT_SCOPE_FLAG_HOST,
                              ZE_EVENT_SCOPE_FLAG_HOST};
        if ((r = zeEventCreate(pool, &ed, &events[i]))) return 0x900 | r;
    }
    ze_device_mem_alloc_desc_t dd = {ZE_STRUCTURE_TYPE_DEVICE_MEM_ALLOC_DESC, NULL, 0, 0};
    void *bounce = NULL;
    if ((r = zeMemAllocDevice(ctx, &dd, BOUNCE, 1 << 16, dev, &bounce))) return 0xe00 | r;
    if (!(*out = malloc(sizeof(**out)))) return 0x800;
    **out = (struct l0list){list, events, n, bounce};
    return 0;
}

// Pinned host memory in the engine's context, or NULL.
void *l0copy_host_alloc(uint64_t size)
{
    ze_host_mem_alloc_desc_t hd = {ZE_STRUCTURE_TYPE_HOST_MEM_ALLOC_DESC, NULL, 0};
    void *p = NULL;
    return ctx && !zeMemAllocHost(ctx, &hd, size, 4096, &p) ? p : NULL;
}

// Copies device memory to host memory, all 512-byte stripes with address bit 9 clear first, then the others.
//
// The rig's CPU (Threadripper 1950X, two dies) interleaves host memory over its dies on that address bit, and a stream
// of device writes loses about 48 ns at the root port at each change of die: 6.15 GB/s for a plain copy, 14.35 split
// like this, and reads by the other cards on that port get their share back. A host without this interleave loses
// nothing measurable from 64 KiB up; smaller copies are faster whole.
//
// The driver's 2D copy keeps only 32 bits of an address's offset in its allocation: past 4 GiB it copies other memory
// (compute-runtime 26.40, silently). So the rows come from an allocation known to end below that, else through a
// buffer of our own, and a host address past it is copied whole.
#define STRIPE 512u
#define SPLIT_MIN (64u << 10)

static int below_4g(const void *ptr, uint64_t size)
{
    void *base = NULL;
    size_t n = 0;
    return !zeMemGetAddressRange(ctx, ptr, &base, &n) && base &&
           (uint64_t)((const char *)ptr - (const char *)base) + size < 1ull << 32;
}

static ze_result_t copy_stripes(ze_command_list_handle_t list, char *dst, const char *src, uint32_t rows,
                                ze_event_handle_t ev)
{
    const uint32_t pitch = 2 * STRIPE;
    ze_result_t r = ZE_RESULT_SUCCESS;
    for (uint32_t x = 0; x < pitch && !r; x += STRIPE) {
        ze_copy_region_t reg = {x, 0, 0, STRIPE, rows, 1};
        r = zeCommandListAppendMemoryCopyRegion(list, dst, &reg, pitch, 0, src, &reg, pitch, 0, x ? ev : NULL, 0, NULL);
    }
    return r;
}

static ze_result_t copy_to_host(struct l0list *l, char *dst, const char *src, uint64_t size, ze_event_handle_t ev)
{
    const uint64_t pitch = 2 * STRIPE;
    uint64_t head = -(uintptr_t)dst & (pitch - 1), rows = (size - head) / pitch, tail = size - head - rows * pitch;
    ze_result_t r;
    if (!below_4g(dst, size)) return zeCommandListAppendMemoryCopy(l->list, dst, src, size, ev, 0, NULL);
    if (head && (r = zeCommandListAppendMemoryCopy(l->list, dst, src, head, NULL, 0, NULL))) return r;
    dst += head;
    src += head;
    if (tail && (r = zeCommandListAppendMemoryCopy(l->list, dst + rows * pitch, src + rows * pitch, tail, NULL, 0,
                                                   NULL)))
        return r;
    int direct = below_4g(src, rows * pitch);
    for (uint64_t n; rows; rows -= n, dst += n * pitch, src += n * pitch) {
        n = rows < BOUNCE / pitch ? rows : BOUNCE / pitch;
        const char *from = src;
        if (!direct) {
            // The buffer is reused: its last reader ends before it is filled, and the fill before it is read.
            if ((r = zeCommandListAppendBarrier(l->list, NULL, 0, NULL)) ||
                (r = zeCommandListAppendMemoryCopy(l->list, l->bounce, src, n * pitch, NULL, 0, NULL)) ||
                (r = zeCommandListAppendBarrier(l->list, NULL, 0, NULL)))
                return r;
            from = l->bounce;
        }
        if ((r = copy_stripes(l->list, dst, from, (uint32_t)n, n == rows ? ev : NULL))) return r;
    }
    return ZE_RESULT_SUCCESS;
}

static int on_device(const void *ptr)
{
    ze_memory_allocation_properties_t ap = {ZE_STRUCTURE_TYPE_MEMORY_ALLOCATION_PROPERTIES, NULL};
    return !zeMemGetAllocProperties(ctx, ptr, &ap, NULL) && ap.type == ZE_MEMORY_TYPE_DEVICE;
}

// Appends n copies that signal event ev once all are done (callers serialise calls).
int l0copy_copy_async(struct l0list *l, void **dst, void **src, uint64_t *size, int n, int ev)
{
    if (ev < 0 || ev >= l->num_events) return 0xa00;
    ze_result_t r = zeEventHostReset(l->events[ev]);
    if (r) return 0xb00 | r;
    for (int i = 0; i < n; i++) {
        ze_event_handle_t done = i == n - 1 ? l->events[ev] : NULL;
        if (size[i] >= SPLIT_MIN && on_device(src[i]) && !on_device(dst[i]))
            r = copy_to_host(l, dst[i], src[i], size[i], done);
        else
            r = zeCommandListAppendMemoryCopy(l->list, dst[i], src[i], size[i], done, 0, NULL);
        if (r) return 0xc00 | r;
    }
    return 0;
}

int l0copy_wait(struct l0list *l, int ev)
{
    if (ev < 0 || ev >= l->num_events) return 0xa00;
    ze_result_t r = zeEventHostSynchronize(l->events[ev], UINT64_MAX);
    return r ? 0xd00 | r : 0;
}
