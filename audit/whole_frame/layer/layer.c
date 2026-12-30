// Vulkan layer for the whole-frame audit. No engine change is needed: it sits
// between wgpu-hal and the driver and writes one JSON line per vkQueueSubmit.
//   cc -O2 -shared -fPIC -o libvela_audit_layer.so layer.c -lpthread
//   VK_LAYER_PATH=$PWD VK_INSTANCE_LAYERS=VK_LAYER_VELA_audit VL_OUT=run.jsonl <app>
// VL_PASSES=1   timestamps around every debug label (needs WGPU_DEBUG=1) and command buffer
// VL_STATS=1    pipeline-statistics queries per label
// VL_EXEC=1     VK_KHR_pipeline_executable_properties for every pipeline
// VL_DUMP=N     live resources after submit N (always once more at exit)
#define _GNU_SOURCE
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <vulkan/vulkan.h>
#include <vulkan/vk_layer.h>
#include <x86intrin.h>
#define EXPORT __attribute__((visibility("default")))

static PFN_vkGetInstanceProcAddr next_gipa;
static PFN_vkGetDeviceProcAddr next_gdpa;
static VkInstance g_instance;
static VkPhysicalDevice g_phys;
static VkDevice g_dev;
static FILE *out;
static int opt_passes, opt_stats, opt_exec, opt_dump = -1;
static double tsc_ns = 0, ts_period = 1;
static uint64_t t0_ns, t0_tsc;
static pthread_mutex_t mu = PTHREAD_MUTEX_INITIALIZER;

static uint64_t now_ns(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return (uint64_t)t.tv_sec * 1000000000ull + (uint64_t)t.tv_nsec; }

// X(name) : every wrapped call is counted and timed.
#define CMDS(X) X(CmdBindPipeline) X(CmdBindDescriptorSets) X(CmdBindVertexBuffers) X(CmdBindIndexBuffer) X(CmdPushConstants) \
 X(CmdDraw) X(CmdDrawIndexed) X(CmdDrawIndirect) X(CmdDrawIndexedIndirect) X(CmdDrawIndexedIndirectCount) X(CmdDrawIndirectCount) X(CmdDispatch) X(CmdDispatchIndirect) \
 X(CmdPipelineBarrier) X(CmdCopyBuffer) X(CmdCopyBufferToImage) X(CmdCopyImage) X(CmdFillBuffer) X(CmdSetViewport) X(CmdSetScissor) \
 X(CmdBeginRenderPass) X(CmdEndRenderPass) X(CmdBeginRendering) X(CmdEndRendering) X(CmdClearColorImage) X(CmdClearDepthStencilImage) \
 X(CmdResetQueryPool) X(CmdWriteTimestamp) X(CmdCopyQueryPoolResults) X(CmdSetBlendConstants) X(CmdSetStencilReference)
#define CALLS(X) CMDS(X) X(BeginCommandBuffer) X(EndCommandBuffer) X(AllocateCommandBuffers) X(ResetCommandPool) X(CreateCommandPool) X(CreateBuffer) X(DestroyBuffer) \
 X(CreateImage) X(DestroyImage) X(CreateImageView) X(CreateBufferView) X(CreateFramebuffer) X(CreateRenderPass) X(CreateSampler) X(CreateDescriptorPool) X(CreateDescriptorSetLayout) X(AllocateDescriptorSets) \
 X(UpdateDescriptorSets) X(CreateGraphicsPipelines) X(CreateComputePipelines) X(CreateShaderModule) X(CreatePipelineLayout) X(AllocateMemory) X(FreeMemory) X(MapMemory) X(FlushMappedMemoryRanges) \
 X(GetFenceStatus) X(GetSemaphoreCounterValue) X(WaitSemaphores) X(WaitForFences) X(QueueSubmit) X(BindBufferMemory) X(BindImageMemory) X(CreateFence) X(CreateSemaphore) X(ResetFences) X(FreeDescriptorSets)
#define E(n) C_##n,
enum { CALLS(E) C_COUNT };
#undef E
#define E(n) "vk" #n,
static const char *call_names[] = { CALLS(E) };
#undef E
static uint32_t cnt[C_COUNT], cnt_prev[C_COUNT];
static uint64_t cyc[C_COUNT], cyc_prev[C_COUNT];
#define E(n) static PFN_vk##n next_##n;
CALLS(E)
#undef E
static PFN_vkSetDebugUtilsObjectNameEXT next_SetName;
static PFN_vkCmdBeginDebugUtilsLabelEXT next_BeginLabel;
static PFN_vkCmdEndDebugUtilsLabelEXT next_EndLabel;
static PFN_vkGetQueryPoolResults next_GetQueryPoolResults;
static PFN_vkCreateQueryPool next_CreateQueryPool;
static PFN_vkCmdBeginQuery next_CmdBeginQuery;
static PFN_vkCmdEndQuery next_CmdEndQuery;
static PFN_vkGetBufferMemoryRequirements next_BufReq;
static PFN_vkGetImageMemoryRequirements next_ImgReq;
static PFN_vkGetCalibratedTimestampsEXT next_Calib;
static PFN_vkGetPipelineExecutablePropertiesKHR next_ExecProps;
static PFN_vkGetPipelineExecutableStatisticsKHR next_ExecStats;
static PFN_vkDestroyDevice next_DestroyDevice;

#define T0 uint64_t _t = __rdtsc()
#define T1(n) do { __atomic_fetch_add(&cyc[C_##n], __rdtsc() - _t, __ATOMIC_RELAXED); __atomic_fetch_add(&cnt[C_##n], 1, __ATOMIC_RELAXED); } while (0)

// ---- objects -------------------------------------------------------------
enum { K_FREE, K_BUF, K_IMG, K_MEM, K_PIPE, K_CB };
typedef struct { uint64_t key; int kind; uint64_t size; char name[72]; char info[96]; VkImageUsageFlags usage; uint64_t copied; char *stats; } Obj;
#define NOBJ 65536
static Obj objs[NOBJ];
static Obj *obj_find(uint64_t key, int kind, int make) {
  uint64_t h = (key * 0x9E3779B97F4A7C15ull) >> 48; Obj *grave = 0;
  for (int i = 0; i < NOBJ; i++) {
    Obj *o = &objs[(h + (uint64_t)i) & (NOBJ - 1)];
    if (o->key == key && o->kind == kind) return o;
    if (o->key == ~0ull && !grave) grave = o;
    if (o->key == 0) { if (!make) return 0; if (grave) o = grave; memset(o, 0, sizeof *o); o->key = key; o->kind = kind; return o; }
  }
  return 0;
}
static void obj_free(uint64_t key, int kind) { pthread_mutex_lock(&mu); Obj *o = obj_find(key, kind, 0); if (o) { free(o->stats); o->stats = 0; o->key = ~0ull; o->kind = K_FREE; } pthread_mutex_unlock(&mu); }
static uint64_t mem_live, mem_peak, copied_bytes;

// ---- gpu spans -----------------------------------------------------------
#define CB_Q 192
#define NSLOT 1024
#define MAXSPAN 80
#define NSTAT 5
typedef struct { VkCommandBuffer cb; uint32_t base, used, nspan, open[8], depth, pending; uint64_t begin_ns; struct { uint32_t a, b; char name[56]; } span[MAXSPAN]; } Slot;
static Slot slots[NSLOT];
static uint32_t slot_next;
static VkQueryPool qp, sp;
static Slot *slot_of(VkCommandBuffer cb) { for (uint32_t i = 0; i < NSLOT; i++) { Slot *s = &slots[(slot_next + NSLOT - 1 - i) % NSLOT]; if (s->cb == cb) return s; } return 0; }
typedef struct { uint32_t idx, n; Slot *s[96]; char *head; uint64_t t_sub0, t_sub1; int used; } Pend;
#define NPEND 64
static Pend pend[NPEND];
static uint32_t pend_head, pend_tail, submits;
static uint64_t cal_cpu, cal_gpu, last_wait0, last_wait1, first_begin;

static uint32_t stamp(Slot *s, VkCommandBuffer cb, VkPipelineStageFlagBits st) {
  if (!s || s->used >= CB_Q) return ~0u;
  uint32_t q = s->base + s->used++;
  next_CmdWriteTimestamp(cb, st, qp, q);
  return q;
}
static void calibrate(void) {
  if (!next_Calib) return;
  VkCalibratedTimestampInfoEXT in[2] = {{VK_STRUCTURE_TYPE_CALIBRATED_TIMESTAMP_INFO_EXT, 0, VK_TIME_DOMAIN_DEVICE_EXT}, {VK_STRUCTURE_TYPE_CALIBRATED_TIMESTAMP_INFO_EXT, 0, VK_TIME_DOMAIN_CLOCK_MONOTONIC_EXT}};
  uint64_t ts[2], dev;
  if (next_Calib(g_dev, 2, in, ts, &dev) == VK_SUCCESS) { cal_gpu = ts[0]; cal_cpu = ts[1]; }
}
static int flush_one(Pend *p, int wait) {
  static uint64_t ts[NSLOT][CB_Q]; uint64_t st[MAXSPAN][NSTAT];
  for (uint32_t i = 0; i < p->n; i++) {
    Slot *s = p->s[i];
    if (!s->used) continue;
    VkResult r = next_GetQueryPoolResults(g_dev, qp, s->base, s->used, sizeof(uint64_t) * s->used, ts[i], 8, VK_QUERY_RESULT_64_BIT | (wait ? VK_QUERY_RESULT_WAIT_BIT : 0));
    if (r != VK_SUCCESS) return 0;
  }
  uint64_t lo = ~0ull, hi = 0;
  for (uint32_t i = 0; i < p->n; i++) if (p->s[i]->used > 1) { if (ts[i][0] < lo) lo = ts[i][0]; uint64_t e = ts[i][p->s[i]->used - 1]; if (e > hi) hi = e; }
  fprintf(out, "%s", p->head);
  if (hi) {
    double b = (double)cal_cpu + ((double)lo - (double)cal_gpu) * ts_period, e = b + (double)(hi - lo) * ts_period;
    fprintf(out, ",\"gpu0\":%.0f,\"gpu1\":%.0f,\"cbs\":[", b, e);
    for (uint32_t i = 0; i < p->n; i++) {
      Slot *s = p->s[i]; Obj *o = obj_find((uint64_t)s->cb, K_CB, 0);
      double cb = s->used > 1 ? (double)(ts[i][s->used - 1] - ts[i][0]) * ts_period : 0;
      if (opt_stats && s->nspan) next_GetQueryPoolResults(g_dev, sp, s->base / CB_Q * MAXSPAN, s->nspan, sizeof st, st, sizeof st[0], VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
      fprintf(out, "%s{\"n\":\"%s\",\"ns\":%.0f,\"at\":%.0f,\"p\":[", i ? "," : "", o ? o->name : "", cb, (double)(ts[i][0] - lo) * ts_period);
      for (uint32_t k = 0; k < s->nspan; k++) {
        uint32_t a = s->span[k].a - s->base, z = s->span[k].b - s->base;
        if (a >= CB_Q || z >= CB_Q) continue;
        fprintf(out, "%s[\"%s\",%.0f,%.0f", k ? "," : "", s->span[k].name, (double)(ts[i][a] - lo) * ts_period, (double)(ts[i][z] - ts[i][a]) * ts_period);
        if (opt_stats) for (int q = 0; q < NSTAT; q++) fprintf(out, ",%llu", (unsigned long long)st[k][q]);
        fprintf(out, "]");
      }
      fprintf(out, "]}");
    }
    fprintf(out, "]");
  }
  fprintf(out, "}\n");
  free(p->head); p->head = 0;
  for (uint32_t i = 0; i < p->n; i++) p->s[i]->pending = 0;
  return 1;
}
static void flush_pending(int wait) { while (pend_tail != pend_head) { if (!flush_one(&pend[pend_tail % NPEND], wait)) break; pend_tail++; } }

static void dump_live(const char *when) {
  fprintf(out, "{\"dump\":\"%s\",\"submits\":%u,\"vkmem\":%llu,\"vkmem_peak\":%llu,\"objs\":[", when, submits, (unsigned long long)mem_live, (unsigned long long)mem_peak);
  int first = 1;
  for (int i = 0; i < NOBJ; i++) {
    Obj *o = &objs[i];
    if (o->key == 0 || o->key == ~0ull || (o->kind != K_BUF && o->kind != K_IMG && o->kind != K_MEM)) continue;
    fprintf(out, "%s[\"%s\",\"%s\",%llu,\"%s\",%llu]", first ? "" : ",", o->kind == K_BUF ? "buf" : o->kind == K_IMG ? "img" : "mem", o->name, (unsigned long long)o->size, o->info, (unsigned long long)o->copied);
    first = 0;
  }
  fprintf(out, "]}\n");
  if (opt_exec) for (int i = 0; i < NOBJ; i++) { Obj *o = &objs[i]; if (o->kind == K_PIPE && o->stats) fprintf(out, "{\"pipe\":\"%s\",\"ms\":%.3f,\"exec\":[%s]}\n", o->name, (double)o->size / 1e6, o->stats); }
  fflush(out);
}
static int finished;
static void finish(void) { if (finished || !out || !g_dev) return; finished = 1; flush_pending(1); dump_live("exit");
  fprintf(out, "{\"totals\":{"); for (int i = 0, f = 1; i < C_COUNT; i++) if (cnt[i]) { fprintf(out, "%s\"%s\":[%u,%.0f]", f ? "" : ",", call_names[i], cnt[i], (double)cyc[i] * tsc_ns); f = 0; } fprintf(out, "}}\n"); fclose(out); out = 0; }

// ---- wrapped commands ------------------------------------------------------
#define CMDWRAP(n, params, args) static VKAPI_ATTR void VKAPI_CALL w_##n params { T0; next_##n args; T1(n); }
CMDWRAP(CmdBindPipeline, (VkCommandBuffer c, VkPipelineBindPoint b, VkPipeline p), (c, b, p))
CMDWRAP(CmdBindDescriptorSets, (VkCommandBuffer c, VkPipelineBindPoint b, VkPipelineLayout l, uint32_t f, uint32_t n, const VkDescriptorSet *s, uint32_t d, const uint32_t *o), (c, b, l, f, n, s, d, o))
CMDWRAP(CmdBindVertexBuffers, (VkCommandBuffer c, uint32_t f, uint32_t n, const VkBuffer *b, const VkDeviceSize *o), (c, f, n, b, o))
CMDWRAP(CmdBindIndexBuffer, (VkCommandBuffer c, VkBuffer b, VkDeviceSize o, VkIndexType t), (c, b, o, t))
CMDWRAP(CmdPushConstants, (VkCommandBuffer c, VkPipelineLayout l, VkShaderStageFlags s, uint32_t o, uint32_t n, const void *p), (c, l, s, o, n, p))
CMDWRAP(CmdDraw, (VkCommandBuffer c, uint32_t a, uint32_t b, uint32_t d, uint32_t e), (c, a, b, d, e))
CMDWRAP(CmdDrawIndexed, (VkCommandBuffer c, uint32_t a, uint32_t b, uint32_t d, int32_t e, uint32_t f), (c, a, b, d, e, f))
CMDWRAP(CmdDrawIndirect, (VkCommandBuffer c, VkBuffer b, VkDeviceSize o, uint32_t n, uint32_t s), (c, b, o, n, s))
CMDWRAP(CmdDrawIndexedIndirect, (VkCommandBuffer c, VkBuffer b, VkDeviceSize o, uint32_t n, uint32_t s), (c, b, o, n, s))
CMDWRAP(CmdDrawIndexedIndirectCount, (VkCommandBuffer c, VkBuffer b, VkDeviceSize o, VkBuffer k, VkDeviceSize ko, uint32_t n, uint32_t s), (c, b, o, k, ko, n, s))
CMDWRAP(CmdDrawIndirectCount, (VkCommandBuffer c, VkBuffer b, VkDeviceSize o, VkBuffer k, VkDeviceSize ko, uint32_t n, uint32_t s), (c, b, o, k, ko, n, s))
CMDWRAP(CmdDispatch, (VkCommandBuffer c, uint32_t x, uint32_t y, uint32_t z), (c, x, y, z))
CMDWRAP(CmdDispatchIndirect, (VkCommandBuffer c, VkBuffer b, VkDeviceSize o), (c, b, o))
CMDWRAP(CmdPipelineBarrier, (VkCommandBuffer c, VkPipelineStageFlags a, VkPipelineStageFlags b, VkDependencyFlags d, uint32_t m, const VkMemoryBarrier *mb, uint32_t n, const VkBufferMemoryBarrier *bb, uint32_t i, const VkImageMemoryBarrier *ib), (c, a, b, d, m, mb, n, bb, i, ib))
CMDWRAP(CmdCopyImage, (VkCommandBuffer c, VkImage a, VkImageLayout al, VkImage b, VkImageLayout bl, uint32_t n, const VkImageCopy *r), (c, a, al, b, bl, n, r))
CMDWRAP(CmdCopyBufferToImage, (VkCommandBuffer c, VkBuffer b, VkImage i, VkImageLayout l, uint32_t n, const VkBufferImageCopy *r), (c, b, i, l, n, r))
CMDWRAP(CmdFillBuffer, (VkCommandBuffer c, VkBuffer b, VkDeviceSize o, VkDeviceSize s, uint32_t d), (c, b, o, s, d))
CMDWRAP(CmdSetViewport, (VkCommandBuffer c, uint32_t f, uint32_t n, const VkViewport *v), (c, f, n, v))
CMDWRAP(CmdSetScissor, (VkCommandBuffer c, uint32_t f, uint32_t n, const VkRect2D *v), (c, f, n, v))
CMDWRAP(CmdBeginRenderPass, (VkCommandBuffer c, const VkRenderPassBeginInfo *i, VkSubpassContents s), (c, i, s))
CMDWRAP(CmdEndRenderPass, (VkCommandBuffer c), (c))
CMDWRAP(CmdBeginRendering, (VkCommandBuffer c, const VkRenderingInfo *i), (c, i))
CMDWRAP(CmdEndRendering, (VkCommandBuffer c), (c))
CMDWRAP(CmdClearColorImage, (VkCommandBuffer c, VkImage i, VkImageLayout l, const VkClearColorValue *v, uint32_t n, const VkImageSubresourceRange *r), (c, i, l, v, n, r))
CMDWRAP(CmdClearDepthStencilImage, (VkCommandBuffer c, VkImage i, VkImageLayout l, const VkClearDepthStencilValue *v, uint32_t n, const VkImageSubresourceRange *r), (c, i, l, v, n, r))
CMDWRAP(CmdResetQueryPool, (VkCommandBuffer c, VkQueryPool q, uint32_t f, uint32_t n), (c, q, f, n))
CMDWRAP(CmdWriteTimestamp, (VkCommandBuffer c, VkPipelineStageFlagBits s, VkQueryPool q, uint32_t i), (c, s, q, i))
CMDWRAP(CmdCopyQueryPoolResults, (VkCommandBuffer c, VkQueryPool q, uint32_t f, uint32_t n, VkBuffer b, VkDeviceSize o, VkDeviceSize s, VkQueryResultFlags g), (c, q, f, n, b, o, s, g))
CMDWRAP(CmdSetBlendConstants, (VkCommandBuffer c, const float b[4]), (c, b))
CMDWRAP(CmdSetStencilReference, (VkCommandBuffer c, VkStencilFaceFlags f, uint32_t r), (c, f, r))
static VKAPI_ATTR void VKAPI_CALL w_CmdCopyBuffer(VkCommandBuffer c, VkBuffer a, VkBuffer b, uint32_t n, const VkBufferCopy *r) {
  T0; next_CmdCopyBuffer(c, a, b, n, r); T1(CmdCopyBuffer);
  uint64_t sum = 0; for (uint32_t i = 0; i < n; i++) sum += r[i].size;
  pthread_mutex_lock(&mu); Obj *o = obj_find((uint64_t)b, K_BUF, 0); if (o) o->copied += sum; copied_bytes += sum; pthread_mutex_unlock(&mu);
}
#define RWRAP(n, params, args) static VKAPI_ATTR VkResult VKAPI_CALL w_##n params { T0; VkResult r = next_##n args; T1(n); return r; }
#define A const VkAllocationCallbacks *a
RWRAP(ResetCommandPool, (VkDevice d, VkCommandPool p, VkCommandPoolResetFlags f), (d, p, f))
RWRAP(CreateCommandPool, (VkDevice d, const VkCommandPoolCreateInfo *i, A, VkCommandPool *o), (d, i, a, o))
RWRAP(AllocateCommandBuffers, (VkDevice d, const VkCommandBufferAllocateInfo *i, VkCommandBuffer *o), (d, i, o))
RWRAP(CreateImageView, (VkDevice d, const VkImageViewCreateInfo *i, A, VkImageView *o), (d, i, a, o))
RWRAP(CreateBufferView, (VkDevice d, const VkBufferViewCreateInfo *i, A, VkBufferView *o), (d, i, a, o))
RWRAP(CreateFramebuffer, (VkDevice d, const VkFramebufferCreateInfo *i, A, VkFramebuffer *o), (d, i, a, o))
RWRAP(CreateRenderPass, (VkDevice d, const VkRenderPassCreateInfo *i, A, VkRenderPass *o), (d, i, a, o))
RWRAP(CreateSampler, (VkDevice d, const VkSamplerCreateInfo *i, A, VkSampler *o), (d, i, a, o))
RWRAP(CreateDescriptorPool, (VkDevice d, const VkDescriptorPoolCreateInfo *i, A, VkDescriptorPool *o), (d, i, a, o))
RWRAP(CreateDescriptorSetLayout, (VkDevice d, const VkDescriptorSetLayoutCreateInfo *i, A, VkDescriptorSetLayout *o), (d, i, a, o))
RWRAP(AllocateDescriptorSets, (VkDevice d, const VkDescriptorSetAllocateInfo *i, VkDescriptorSet *o), (d, i, o))
RWRAP(FreeDescriptorSets, (VkDevice d, VkDescriptorPool p, uint32_t n, const VkDescriptorSet *s), (d, p, n, s))
static VKAPI_ATTR void VKAPI_CALL w_UpdateDescriptorSets(VkDevice d, uint32_t n, const VkWriteDescriptorSet *w, uint32_t m, const VkCopyDescriptorSet *c) { T0; next_UpdateDescriptorSets(d, n, w, m, c); T1(UpdateDescriptorSets); }
RWRAP(CreateShaderModule, (VkDevice d, const VkShaderModuleCreateInfo *i, A, VkShaderModule *o), (d, i, a, o))
RWRAP(CreatePipelineLayout, (VkDevice d, const VkPipelineLayoutCreateInfo *i, A, VkPipelineLayout *o), (d, i, a, o))
RWRAP(MapMemory, (VkDevice d, VkDeviceMemory m, VkDeviceSize o, VkDeviceSize s, VkMemoryMapFlags f, void **p), (d, m, o, s, f, p))
RWRAP(FlushMappedMemoryRanges, (VkDevice d, uint32_t n, const VkMappedMemoryRange *m), (d, n, m))
RWRAP(GetFenceStatus, (VkDevice d, VkFence f), (d, f))
RWRAP(GetSemaphoreCounterValue, (VkDevice d, VkSemaphore s, uint64_t *v), (d, s, v))
RWRAP(BindBufferMemory, (VkDevice d, VkBuffer b, VkDeviceMemory m, VkDeviceSize o), (d, b, m, o))
RWRAP(BindImageMemory, (VkDevice d, VkImage b, VkDeviceMemory m, VkDeviceSize o), (d, b, m, o))
RWRAP(CreateFence, (VkDevice d, const VkFenceCreateInfo *i, A, VkFence *o), (d, i, a, o))
RWRAP(CreateSemaphore, (VkDevice d, const VkSemaphoreCreateInfo *i, A, VkSemaphore *o), (d, i, a, o))
RWRAP(ResetFences, (VkDevice d, uint32_t n, const VkFence *f), (d, n, f))
static VKAPI_ATTR VkResult VKAPI_CALL w_WaitSemaphores(VkDevice d, const VkSemaphoreWaitInfo *i, uint64_t t) { last_wait0 = now_ns(); T0; VkResult r = next_WaitSemaphores(d, i, t); T1(WaitSemaphores); last_wait1 = now_ns(); return r; }
static VKAPI_ATTR VkResult VKAPI_CALL w_WaitForFences(VkDevice d, uint32_t n, const VkFence *f, VkBool32 all, uint64_t t) { last_wait0 = now_ns(); T0; VkResult r = next_WaitForFences(d, n, f, all, t); T1(WaitForFences); last_wait1 = now_ns(); return r; }

static VKAPI_ATTR VkResult VKAPI_CALL w_CreateBuffer(VkDevice d, const VkBufferCreateInfo *i, A, VkBuffer *o) {
  T0; VkResult r = next_CreateBuffer(d, i, a, o); T1(CreateBuffer);
  if (r == VK_SUCCESS) { VkMemoryRequirements q; next_BufReq(d, *o, &q); pthread_mutex_lock(&mu); Obj *b = obj_find((uint64_t)*o, K_BUF, 1); if (b) { b->size = q.size; snprintf(b->info, sizeof b->info, "usage 0x%x", i->usage); } pthread_mutex_unlock(&mu); }
  return r;
}
static VKAPI_ATTR void VKAPI_CALL w_DestroyBuffer(VkDevice d, VkBuffer b, A) { T0; next_DestroyBuffer(d, b, a); T1(DestroyBuffer); obj_free((uint64_t)b, K_BUF); }
static VKAPI_ATTR VkResult VKAPI_CALL w_CreateImage(VkDevice d, const VkImageCreateInfo *i, A, VkImage *o) {
  T0; VkResult r = next_CreateImage(d, i, a, o); T1(CreateImage);
  if (r == VK_SUCCESS) { VkMemoryRequirements q; next_ImgReq(d, *o, &q); pthread_mutex_lock(&mu); Obj *b = obj_find((uint64_t)*o, K_IMG, 1); if (b) { b->size = q.size; snprintf(b->info, sizeof b->info, "%ux%ux%u mips %u layers %u fmt %d usage 0x%x", i->extent.width, i->extent.height, i->extent.depth, i->mipLevels, i->arrayLayers, i->format, i->usage); } pthread_mutex_unlock(&mu); }
  return r;
}
static VKAPI_ATTR void VKAPI_CALL w_DestroyImage(VkDevice d, VkImage b, A) { T0; next_DestroyImage(d, b, a); T1(DestroyImage); obj_free((uint64_t)b, K_IMG); }
static VKAPI_ATTR VkResult VKAPI_CALL w_AllocateMemory(VkDevice d, const VkMemoryAllocateInfo *i, A, VkDeviceMemory *o) {
  T0; VkResult r = next_AllocateMemory(d, i, a, o); T1(AllocateMemory);
  if (r == VK_SUCCESS) { pthread_mutex_lock(&mu); Obj *m = obj_find((uint64_t)*o, K_MEM, 1); if (m) { m->size = i->allocationSize; snprintf(m->info, sizeof m->info, "type %u", i->memoryTypeIndex); mem_live += m->size; if (mem_live > mem_peak) mem_peak = mem_live; } pthread_mutex_unlock(&mu); }
  return r;
}
static VKAPI_ATTR void VKAPI_CALL w_FreeMemory(VkDevice d, VkDeviceMemory m, A) { pthread_mutex_lock(&mu); Obj *o = obj_find((uint64_t)m, K_MEM, 0); if (o) mem_live -= o->size; pthread_mutex_unlock(&mu); T0; next_FreeMemory(d, m, a); T1(FreeMemory); obj_free((uint64_t)m, K_MEM); }

static void exec_stats(VkPipeline p, uint64_t ns) {
  char *buf = 0; size_t len = 0;
  if (opt_exec && next_ExecProps) {
    VkPipelineInfoKHR pi = {VK_STRUCTURE_TYPE_PIPELINE_INFO_KHR, 0, p}; uint32_t n = 0;
    next_ExecProps(g_dev, &pi, &n, 0);
    VkPipelineExecutablePropertiesKHR pr[8]; if (n > 8) n = 8;
    for (uint32_t i = 0; i < n; i++) { pr[i].sType = VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_PROPERTIES_KHR; pr[i].pNext = 0; }
    next_ExecProps(g_dev, &pi, &n, pr);
    FILE *f = open_memstream(&buf, &len);
    for (uint32_t i = 0; i < n; i++) {
      VkPipelineExecutableInfoKHR ei = {VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_INFO_KHR, 0, p, i}; uint32_t m = 0;
      next_ExecStats(g_dev, &ei, &m, 0); if (m > 64) m = 64;
      VkPipelineExecutableStatisticKHR s[64]; for (uint32_t k = 0; k < m; k++) { s[k].sType = VK_STRUCTURE_TYPE_PIPELINE_EXECUTABLE_STATISTIC_KHR; s[k].pNext = 0; }
      next_ExecStats(g_dev, &ei, &m, s);
      fprintf(f, "%s{\"exe\":\"%s\",\"subgroup\":%u", i ? "," : "", pr[i].name, pr[i].subgroupSize);
      for (uint32_t k = 0; k < m; k++) { double v = s[k].format == VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_FLOAT64_KHR ? s[k].value.f64 : s[k].format == VK_PIPELINE_EXECUTABLE_STATISTIC_FORMAT_BOOL32_KHR ? s[k].value.b32 : (double)s[k].value.u64; fprintf(f, ",\"%s\":%.6g", s[k].name, v); }
      fprintf(f, "}");
    }
    fclose(f);
  }
  pthread_mutex_lock(&mu); Obj *o = obj_find((uint64_t)p, K_PIPE, 1); if (o) { o->size = ns; o->stats = buf; } pthread_mutex_unlock(&mu);
}
static VKAPI_ATTR VkResult VKAPI_CALL w_CreateGraphicsPipelines(VkDevice d, VkPipelineCache c, uint32_t n, const VkGraphicsPipelineCreateInfo *i, A, VkPipeline *o) {
  VkGraphicsPipelineCreateInfo x = i[0]; if (opt_exec) x.flags |= VK_PIPELINE_CREATE_CAPTURE_STATISTICS_BIT_KHR;
  uint64_t s = now_ns(); T0; VkResult r = next_CreateGraphicsPipelines(d, c, n, n == 1 ? &x : i, a, o); T1(CreateGraphicsPipelines); uint64_t e = now_ns();
  if (r == VK_SUCCESS) for (uint32_t k = 0; k < n; k++) exec_stats(o[k], e - s);
  return r;
}
static VKAPI_ATTR VkResult VKAPI_CALL w_CreateComputePipelines(VkDevice d, VkPipelineCache c, uint32_t n, const VkComputePipelineCreateInfo *i, A, VkPipeline *o) {
  VkComputePipelineCreateInfo x = i[0]; if (opt_exec) x.flags |= VK_PIPELINE_CREATE_CAPTURE_STATISTICS_BIT_KHR;
  uint64_t s = now_ns(); T0; VkResult r = next_CreateComputePipelines(d, c, n, n == 1 ? &x : i, a, o); T1(CreateComputePipelines); uint64_t e = now_ns();
  if (r == VK_SUCCESS) for (uint32_t k = 0; k < n; k++) exec_stats(o[k], e - s);
  return r;
}
static void clean(char *dst, size_t n, const char *src) { size_t j = 0; for (size_t i = 0; src && src[i] && j + 1 < n; i++) { char c = src[i]; if (c == '"' || c == '\\' || (unsigned char)c < 32) c = '_'; dst[j++] = c; } dst[j] = 0; }
static VKAPI_ATTR VkResult VKAPI_CALL w_SetName(VkDevice d, const VkDebugUtilsObjectNameInfoEXT *i) {
  int k = i->objectType == VK_OBJECT_TYPE_BUFFER ? K_BUF : i->objectType == VK_OBJECT_TYPE_IMAGE ? K_IMG : i->objectType == VK_OBJECT_TYPE_PIPELINE ? K_PIPE : i->objectType == VK_OBJECT_TYPE_COMMAND_BUFFER ? K_CB : K_FREE;
  if (k) { pthread_mutex_lock(&mu); Obj *o = obj_find(i->objectHandle, k, 1); if (o) clean(o->name, sizeof o->name, i->pObjectName); pthread_mutex_unlock(&mu); }
  return next_SetName ? next_SetName(d, i) : VK_SUCCESS;
}
static VKAPI_ATTR void VKAPI_CALL w_BeginLabel(VkCommandBuffer cb, const VkDebugUtilsLabelEXT *l) {
  if (opt_passes) { pthread_mutex_lock(&mu); Slot *s = slot_of(cb);
    if (s && s->nspan < MAXSPAN && s->depth < 8) { uint32_t k = s->nspan++; s->open[s->depth++] = k; clean(s->span[k].name, sizeof s->span[k].name, l->pLabelName); s->span[k].b = ~0u; s->span[k].a = stamp(s, cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT); if (opt_stats && s->depth == 1) next_CmdBeginQuery(cb, sp, s->base / CB_Q * MAXSPAN + k, 0); }
    pthread_mutex_unlock(&mu); }
  if (next_BeginLabel) next_BeginLabel(cb, l);
}
static VKAPI_ATTR void VKAPI_CALL w_EndLabel(VkCommandBuffer cb) {
  if (next_EndLabel) next_EndLabel(cb);
  if (opt_passes) { pthread_mutex_lock(&mu); Slot *s = slot_of(cb); if (s && s->depth) { uint32_t k = s->open[--s->depth]; if (opt_stats && s->depth == 0) next_CmdEndQuery(cb, sp, s->base / CB_Q * MAXSPAN + k); s->span[k].b = stamp(s, cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT); } pthread_mutex_unlock(&mu); }
}
static VKAPI_ATTR VkResult VKAPI_CALL w_BeginCommandBuffer(VkCommandBuffer cb, const VkCommandBufferBeginInfo *i) {
  uint64_t n = now_ns(); T0; VkResult r = next_BeginCommandBuffer(cb, i); T1(BeginCommandBuffer);
  pthread_mutex_lock(&mu); if (!first_begin) first_begin = n;
  if (qp) { Slot *s = 0; for (int k = 0; k < NSLOT; k++) { Slot *c = &slots[slot_next++ % NSLOT]; if (!c->pending) { s = c; break; } }
    if (s) { uint32_t base = (uint32_t)(s - slots) * CB_Q; for (int k = 0; k < NSLOT; k++) if (slots[k].cb == cb && !slots[k].pending) slots[k].cb = 0; memset(s, 0, sizeof *s); s->cb = cb; s->base = base; s->begin_ns = n; next_CmdResetQueryPool(cb, qp, base, CB_Q); if (opt_stats) next_CmdResetQueryPool(cb, sp, base / CB_Q * MAXSPAN, MAXSPAN); stamp(s, cb, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT); } }
  pthread_mutex_unlock(&mu); return r;
}
static VKAPI_ATTR VkResult VKAPI_CALL w_EndCommandBuffer(VkCommandBuffer cb) { if (qp) { pthread_mutex_lock(&mu); stamp(slot_of(cb), cb, VK_PIPELINE_STAGE_BOTTOM_OF_PIPE_BIT); pthread_mutex_unlock(&mu); } T0; VkResult r = next_EndCommandBuffer(cb); T1(EndCommandBuffer); return r; }
static VKAPI_ATTR VkResult VKAPI_CALL w_QueueSubmit(VkQueue q, uint32_t n, const VkSubmitInfo *si, VkFence f) {
  uint64_t s0 = now_ns(); T0; VkResult r = next_QueueSubmit(q, n, si, f); T1(QueueSubmit); uint64_t s1 = now_ns();
  pthread_mutex_lock(&mu);
  if (out) {
    if (pend_head - pend_tail >= NPEND - 1) flush_pending(1); else flush_pending(0);
    Pend *p = &pend[pend_head % NPEND]; memset(p, 0, sizeof *p); p->idx = submits++;
    for (uint32_t i = 0; i < n; i++) for (uint32_t k = 0; k < si[i].commandBufferCount && p->n < 96; k++) { Slot *s = slot_of(si[i].pCommandBuffers[k]); if (s) { s->pending = 1; p->s[p->n++] = s; } }
    size_t len; FILE *h = open_memstream(&p->head, &len);
    fprintf(h, "{\"s\":%u,\"sub0\":%llu,\"sub1\":%llu,\"begin\":%llu,\"wait0\":%llu,\"wait1\":%llu,\"copied\":%llu,\"vkmem\":%llu,\"c\":{", p->idx, (unsigned long long)s0, (unsigned long long)s1, (unsigned long long)first_begin, (unsigned long long)last_wait0, (unsigned long long)last_wait1, (unsigned long long)copied_bytes, (unsigned long long)mem_live);
    for (int i = 0, first = 1; i < C_COUNT; i++) { uint32_t dc = cnt[i] - cnt_prev[i]; if (dc) { fprintf(h, "%s\"%s\":[%u,%.0f]", first ? "" : ",", call_names[i] + 2, dc, (double)(cyc[i] - cyc_prev[i]) * tsc_ns); first = 0; } cnt_prev[i] = cnt[i]; cyc_prev[i] = cyc[i]; }
    fprintf(h, "}"); fclose(h);
    first_begin = 0; copied_bytes = 0; pend_head++;
    if (opt_dump >= 0 && (int)submits == opt_dump) dump_live("frame");
    if (submits % 32 == 1) calibrate();
  }
  pthread_mutex_unlock(&mu); return r;
}
static VKAPI_ATTR void VKAPI_CALL w_DestroyDevice(VkDevice d, A) { pthread_mutex_lock(&mu); finish(); pthread_mutex_unlock(&mu); next_DestroyDevice(d, a); }

static VKAPI_ATTR VkResult VKAPI_CALL w_CreateDevice(VkPhysicalDevice pd, const VkDeviceCreateInfo *ci, A, VkDevice *o) {
  VkLayerDeviceCreateInfo *l = (VkLayerDeviceCreateInfo *)ci->pNext;
  while (l && !(l->sType == VK_STRUCTURE_TYPE_LOADER_DEVICE_CREATE_INFO && l->function == VK_LAYER_LINK_INFO)) l = (VkLayerDeviceCreateInfo *)l->pNext;
  if (!l) return VK_ERROR_INITIALIZATION_FAILED;
  PFN_vkGetInstanceProcAddr gi = l->u.pLayerInfo->pfnNextGetInstanceProcAddr; next_gdpa = l->u.pLayerInfo->pfnNextGetDeviceProcAddr; l->u.pLayerInfo = l->u.pLayerInfo->pNext;
  PFN_vkCreateDevice create = (PFN_vkCreateDevice)gi(g_instance, "vkCreateDevice");
  PFN_vkEnumerateDeviceExtensionProperties ee = (PFN_vkEnumerateDeviceExtensionProperties)gi(g_instance, "vkEnumerateDeviceExtensionProperties");
  uint32_t ne = 0; ee(pd, 0, &ne, 0); VkExtensionProperties *ep = calloc(ne, sizeof *ep); ee(pd, 0, &ne, ep);
  const char **ex = calloc(ci->enabledExtensionCount + 4, sizeof *ex); uint32_t n = 0; for (; n < ci->enabledExtensionCount; n++) ex[n] = ci->ppEnabledExtensionNames[n];
  int cal = 0, exe = 0;
  for (uint32_t i = 0; i < ne; i++) { if (!strcmp(ep[i].extensionName, "VK_EXT_calibrated_timestamps")) cal = 1; if (!strcmp(ep[i].extensionName, "VK_KHR_pipeline_executable_properties")) exe = 1; }
  for (uint32_t i = 0; i < ci->enabledExtensionCount; i++) { if (!strcmp(ex[i], "VK_EXT_calibrated_timestamps")) cal = 2; }
  if (cal == 1) ex[n++] = "VK_EXT_calibrated_timestamps";
  VkDeviceCreateInfo c = *ci; VkPhysicalDevicePipelineExecutablePropertiesFeaturesKHR pf = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PIPELINE_EXECUTABLE_PROPERTIES_FEATURES_KHR, (void *)ci->pNext, VK_TRUE};
  if (opt_exec && exe) { ex[n++] = "VK_KHR_pipeline_executable_properties"; c.pNext = &pf; }
  c.enabledExtensionCount = n; c.ppEnabledExtensionNames = ex;
  VkPhysicalDeviceFeatures feat; if (ci->pEnabledFeatures) { feat = *ci->pEnabledFeatures; if (opt_stats) feat.pipelineStatisticsQuery = VK_TRUE; c.pEnabledFeatures = &feat; }
  else if (opt_stats) for (VkBaseOutStructure *b = (VkBaseOutStructure *)ci->pNext; b; b = b->pNext) if (b->sType == VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2) ((VkPhysicalDeviceFeatures2 *)b)->features.pipelineStatisticsQuery = VK_TRUE;
  VkResult r = create(pd, &c, a, o); free(ep); free(ex); if (r != VK_SUCCESS) return r;
  g_dev = *o; g_phys = pd;
#define E(n) next_##n = (PFN_vk##n)next_gdpa(*o, "vk" #n);
  CALLS(E)
#undef E
  if (!next_WaitSemaphores) next_WaitSemaphores = (PFN_vkWaitSemaphores)next_gdpa(*o, "vkWaitSemaphoresKHR");
  if (!next_GetSemaphoreCounterValue) next_GetSemaphoreCounterValue = (PFN_vkGetSemaphoreCounterValue)next_gdpa(*o, "vkGetSemaphoreCounterValueKHR");
  if (!next_CmdDrawIndexedIndirectCount) { next_CmdDrawIndexedIndirectCount = (PFN_vkCmdDrawIndexedIndirectCount)next_gdpa(*o, "vkCmdDrawIndexedIndirectCountKHR"); next_CmdDrawIndirectCount = (PFN_vkCmdDrawIndirectCount)next_gdpa(*o, "vkCmdDrawIndirectCountKHR"); }
  next_GetQueryPoolResults = (void *)next_gdpa(*o, "vkGetQueryPoolResults"); next_CreateQueryPool = (void *)next_gdpa(*o, "vkCreateQueryPool"); next_CmdBeginQuery = (void *)next_gdpa(*o, "vkCmdBeginQuery"); next_CmdEndQuery = (void *)next_gdpa(*o, "vkCmdEndQuery");
  next_BufReq = (void *)next_gdpa(*o, "vkGetBufferMemoryRequirements"); next_ImgReq = (void *)next_gdpa(*o, "vkGetImageMemoryRequirements"); next_Calib = cal ? (void *)next_gdpa(*o, "vkGetCalibratedTimestampsEXT") : 0;
  next_ExecProps = (void *)next_gdpa(*o, "vkGetPipelineExecutablePropertiesKHR"); next_ExecStats = (void *)next_gdpa(*o, "vkGetPipelineExecutableStatisticsKHR"); next_DestroyDevice = (void *)next_gdpa(*o, "vkDestroyDevice");
  next_SetName = (void *)next_gdpa(*o, "vkSetDebugUtilsObjectNameEXT"); next_BeginLabel = (void *)next_gdpa(*o, "vkCmdBeginDebugUtilsLabelEXT"); next_EndLabel = (void *)next_gdpa(*o, "vkCmdEndDebugUtilsLabelEXT");
  VkQueryPoolCreateInfo qi = {VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO, 0, 0, VK_QUERY_TYPE_TIMESTAMP, NSLOT * CB_Q, 0};
  if (!getenv("VL_NO_GPU")) next_CreateQueryPool(*o, &qi, 0, &qp);
  if (opt_stats) { VkQueryPoolCreateInfo q2 = {VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO, 0, 0, VK_QUERY_TYPE_PIPELINE_STATISTICS, NSLOT * MAXSPAN, VK_QUERY_PIPELINE_STATISTIC_INPUT_ASSEMBLY_PRIMITIVES_BIT | VK_QUERY_PIPELINE_STATISTIC_VERTEX_SHADER_INVOCATIONS_BIT | VK_QUERY_PIPELINE_STATISTIC_CLIPPING_PRIMITIVES_BIT | VK_QUERY_PIPELINE_STATISTIC_FRAGMENT_SHADER_INVOCATIONS_BIT | VK_QUERY_PIPELINE_STATISTIC_COMPUTE_SHADER_INVOCATIONS_BIT}; if (next_CreateQueryPool(*o, &q2, 0, &sp) != VK_SUCCESS) opt_stats = 0; }
  calibrate(); fprintf(out, "{\"device_created_ns\":%llu,\"calibrated\":%d,\"exec\":%d}\n", (unsigned long long)now_ns(), cal, exe);
  return r;
}
static VKAPI_ATTR VkResult VKAPI_CALL w_CreateInstance(const VkInstanceCreateInfo *ci, A, VkInstance *o) {
  VkLayerInstanceCreateInfo *l = (VkLayerInstanceCreateInfo *)ci->pNext;
  while (l && !(l->sType == VK_STRUCTURE_TYPE_LOADER_INSTANCE_CREATE_INFO && l->function == VK_LAYER_LINK_INFO)) l = (VkLayerInstanceCreateInfo *)l->pNext;
  if (!l) return VK_ERROR_INITIALIZATION_FAILED;
  next_gipa = l->u.pLayerInfo->pfnNextGetInstanceProcAddr; l->u.pLayerInfo = l->u.pLayerInfo->pNext;
  VkResult r = ((PFN_vkCreateInstance)next_gipa(0, "vkCreateInstance"))(ci, a, o); if (r != VK_SUCCESS) return r;
  g_instance = *o;
  if (!out) { const char *p = getenv("VL_OUT"); out = fopen(p ? p : "vela_layer.jsonl", "w"); if (!out) out = stderr; setvbuf(out, 0, _IOFBF, 1 << 20);
    opt_passes = getenv("VL_PASSES") != 0; opt_stats = getenv("VL_STATS") != 0; opt_exec = getenv("VL_EXEC") != 0; if (getenv("VL_DUMP")) opt_dump = atoi(getenv("VL_DUMP"));
    t0_ns = now_ns(); t0_tsc = __rdtsc(); struct timespec w = {0, 20000000}; nanosleep(&w, 0); tsc_ns = (double)(now_ns() - t0_ns) / (double)(__rdtsc() - t0_tsc); atexit(finish); }
  PFN_vkEnumeratePhysicalDevices ep = (PFN_vkEnumeratePhysicalDevices)next_gipa(*o, "vkEnumeratePhysicalDevices"); PFN_vkGetPhysicalDeviceProperties gp = (PFN_vkGetPhysicalDeviceProperties)next_gipa(*o, "vkGetPhysicalDeviceProperties");
  VkPhysicalDevice pd[8]; uint32_t n = 8; if (ep && gp && ep(*o, &n, pd) >= 0) for (uint32_t i = 0; i < n; i++) { VkPhysicalDeviceProperties pr; gp(pd[i], &pr); if (pr.vendorID == 0x10de) ts_period = pr.limits.timestampPeriod; }
  return r;
}
#define E(n) if (!strcmp(name, "vk" #n)) return next_##n ? (PFN_vkVoidFunction)w_##n : 0;
static VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL w_gdpa(VkDevice d, const char *name) {
  if (!strcmp(name, "vkGetDeviceProcAddr")) return (PFN_vkVoidFunction)w_gdpa;
  CALLS(E)
  if (!strcmp(name, "vkWaitSemaphoresKHR")) return (PFN_vkVoidFunction)w_WaitSemaphores;
  if (!strcmp(name, "vkGetSemaphoreCounterValueKHR")) return (PFN_vkVoidFunction)w_GetSemaphoreCounterValue;
  if (!strcmp(name, "vkCmdDrawIndexedIndirectCountKHR")) return (PFN_vkVoidFunction)w_CmdDrawIndexedIndirectCount;
  if (!strcmp(name, "vkCmdDrawIndirectCountKHR")) return (PFN_vkVoidFunction)w_CmdDrawIndirectCount;
  if (!strcmp(name, "vkDestroyDevice")) return (PFN_vkVoidFunction)w_DestroyDevice;
  if (!strcmp(name, "vkSetDebugUtilsObjectNameEXT")) return (PFN_vkVoidFunction)w_SetName;
  if (!strcmp(name, "vkCmdBeginDebugUtilsLabelEXT")) return (PFN_vkVoidFunction)w_BeginLabel;
  if (!strcmp(name, "vkCmdEndDebugUtilsLabelEXT")) return (PFN_vkVoidFunction)w_EndLabel;
  return next_gdpa(d, name);
}
static VKAPI_ATTR PFN_vkVoidFunction VKAPI_CALL w_gipa(VkInstance i, const char *name) {
  if (!strcmp(name, "vkGetInstanceProcAddr")) return (PFN_vkVoidFunction)w_gipa;
  if (!strcmp(name, "vkCreateInstance")) return (PFN_vkVoidFunction)w_CreateInstance;
  if (!strcmp(name, "vkCreateDevice")) return (PFN_vkVoidFunction)w_CreateDevice;
  if (!strcmp(name, "vkGetDeviceProcAddr")) return (PFN_vkVoidFunction)w_gdpa;
  if (!strcmp(name, "vkSetDebugUtilsObjectNameEXT")) return (PFN_vkVoidFunction)w_SetName;
  if (!strcmp(name, "vkCmdBeginDebugUtilsLabelEXT")) return (PFN_vkVoidFunction)w_BeginLabel;
  if (!strcmp(name, "vkCmdEndDebugUtilsLabelEXT")) return (PFN_vkVoidFunction)w_EndLabel;
  if (g_dev) { CALLS(E) if (!strcmp(name, "vkDestroyDevice")) return (PFN_vkVoidFunction)w_DestroyDevice; }
  return next_gipa ? next_gipa(i, name) : 0;
}
EXPORT VKAPI_ATTR VkResult VKAPI_CALL vkNegotiateLoaderLayerInterfaceVersion(VkNegotiateLayerInterface *p) { if (p->loaderLayerInterfaceVersion > 2) p->loaderLayerInterfaceVersion = 2; p->pfnGetInstanceProcAddr = w_gipa; p->pfnGetDeviceProcAddr = w_gdpa; p->pfnGetPhysicalDeviceProcAddr = 0; return VK_SUCCESS; }
