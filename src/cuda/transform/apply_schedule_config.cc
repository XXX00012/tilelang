/*!
 * \file apply_schedule_config.cc
 * \brief Apply CUDA scheduling overrides before scheduling and layout
 * inference.
 */

#include <tvm/ir/transform.h>
#include <tvm/tirx/op.h>
#include <tvm/tirx/stmt_functor.h>
#include <tvm/tirx/transform.h>

#include <limits>
#include <utility>

#include "cuda/op/builtin.h"
#include "op/copy.h"
#include "op/operator.h"
#include "op/utils.h"
#include "support/check.h"
#include "transform/common/attr.h"

namespace tvm {
namespace tl {

using namespace tirx;
using namespace ffi;

namespace {

Optional<Integer> ReadIntegerConfig(const tvm::transform::PassContext &ctx,
                                    const char *key, int64_t min_value,
                                    int64_t max_value) {
  Optional<Integer> value = ctx->GetConfig<Integer>(key);
  if (value.defined()) {
    int64_t number = value.value()->value;
    ICHECK(number >= min_value && number <= max_value)
        << key << " must be in [" << min_value << ", " << max_value << "], got "
        << number;
  }
  return value;
}

class ScheduleConfigApplier : public StmtExprMutator {
public:
  explicit ScheduleConfigApplier(const tvm::transform::PassContext &ctx)
      : num_stages_(ReadIntegerConfig(ctx, kScheduleNumStages, 0,
                                      std::numeric_limits<int>::max())),
        coalesced_width_(ReadIntegerConfig(ctx, kScheduleCoalescedWidth, 1,
                                           std::numeric_limits<int>::max())),
        gemm_warp_policy_(
            ReadIntegerConfig(ctx, kScheduleGemmWarpPolicy, 0, 2)),
        prefer_instruction_(ctx->GetConfig<String>(kSchedulePreferInstruction)),
        disable_tma_(ctx->GetConfig<Bool>(kScheduleDisableTMA)) {
    if (prefer_instruction_.has_value()) {
      const String &instruction = prefer_instruction_.value();
      ICHECK(instruction == "sync" || instruction == "cp_async" ||
             instruction == "tma")
          << kSchedulePreferInstruction
          << " must be sync, cp_async, or tma, got " << instruction;
    }
    if (Optional<String> policy =
            ctx->GetConfig<String>(kScheduleEvictionPolicy)) {
      const String &name = policy.value();
      ICHECK(name == "evict_normal" || name == "evict_first" ||
             name == "evict_last")
          << kScheduleEvictionPolicy
          << " must be evict_normal, evict_first, or evict_last, got " << name;
      eviction_policy_ = Integer(name == "evict_first"  ? 1
                                 : name == "evict_last" ? 2
                                                        : 0);
    }
  }

  PrimFunc Rewrite(PrimFunc func) {
    Stmt body = VisitStmt(func->body);
    func.CopyOnWrite()->body = std::move(body);
    return func;
  }

private:
  Stmt VisitStmt_(const ForNode *op) final {
    bool outermost_parallel =
        op->kind == ForKind::kParallel && parallel_depth_ == 0;
    if (op->kind == ForKind::kParallel) {
      ++parallel_depth_;
    }
    For loop = Downcast<For>(StmtExprMutator::VisitStmt_(op));
    if (op->kind == ForKind::kParallel) {
      --parallel_depth_;
    }
    Map<String, Any> annotations = loop->annotations;
    bool pipelined =
        annotations.count(attr::kPipelined) || annotations.count("num_stages");
    annotations.erase(attr::kPipelined);
    bool manual_pipeline = annotations.count("tl_pipeline_order") ||
                           annotations.count("tl_pipeline_stage") ||
                           annotations.count("software_pipeline_order") ||
                           annotations.count("software_pipeline_stage");
    if (pipelined && !manual_pipeline && num_stages_.defined()) {
      if (num_stages_.value()->value == 0) {
        annotations.erase("num_stages");
      } else {
        annotations.Set("num_stages", num_stages_.value());
      }
    }
    if (outermost_parallel && coalesced_width_.defined()) {
      annotations.Set("coalesced_width", coalesced_width_.value());
    }
    loop.CopyOnWrite()->annotations = std::move(annotations);
    return loop;
  }

  PrimExpr VisitExpr_(const CallNode *op) final {
    Call call = Downcast<Call>(StmtExprMutator::VisitExpr_(op));
    static const Op &copy_op = Op::Get("tl.tileop.copy");
    static const Op &async_copy_op = Op::Get("tl.tileop.async_copy");
    static const Op &tma_copy_op = Op::Get("tl.tileop.tma_copy");
    if (call->op.same_as(copy_op) || call->op.same_as(async_copy_op) ||
        call->op.same_as(tma_copy_op)) {
      return RewriteCopy_(call, call->op.same_as(copy_op));
    }
    if (!gemm_warp_policy_.defined()) {
      return call;
    }
    const auto *callee = call->op.as<OpNode>();
    if (callee == nullptr) {
      return call;
    }
    const String &name = callee->name;
    int policy_index = -1;
    if (name == "tl.tileop.gemm" || name == "tl.tileop.wgmma_gemm" ||
        name == "tl.tileop.tcgen05_gemm" ||
        name == "tl.tileop.gemm_blockscaled" ||
        name == "tl.tileop.tcgen05_gemm_blockscaled") {
      policy_index = 8;
    } else if (name == "tl.tileop.gemm_sp" ||
               name == "tl.tileop.wgmma_gemm_sp" ||
               name == "tl.tileop.tcgen05_gemm_sp") {
      policy_index = 10;
    }
    if (policy_index >= 0) {
      ICHECK_GT(call->args.size(), policy_index) << name;
      call.CopyOnWrite()->args.Set(policy_index, gemm_warp_policy_.value());
    }
    return call;
  }

  Call RewriteCopy_(Call call, bool ordinary_copy) const {
    Map<String, ObjectRef> annotations = call->annotations;
    if (coalesced_width_.defined()) {
      annotations.Set("coalesced_width", coalesced_width_.value());
    }
    if (eviction_policy_.defined()) {
      annotations.Set("eviction_policy", eviction_policy_.value());
    }
    // Explicit async APIs own their synchronization and instruction family.
    if (ordinary_copy) {
      if (disable_tma_.defined()) {
        annotations.Set("disable_tma", disable_tma_.value());
      }
      if (prefer_instruction_.has_value()) {
        TileOperator tile_op = ParseOperator(call);
        const auto *copy = tile_op.as<CopyNode>();
        ICHECK(copy != nullptr);
        bool global_to_shared =
            IsGlobalBuffer(copy->src) && IsSharedBuffer(copy->dst);
        bool shared_to_global =
            IsSharedBuffer(copy->src) && IsGlobalBuffer(copy->dst);
        const String &instruction = prefer_instruction_.value();
        if (global_to_shared ||
            (shared_to_global && instruction != "cp_async")) {
          annotations.Set("prefer_instruction", StringImm(instruction));
        }
      }
    }
    call.CopyOnWrite()->annotations = std::move(annotations);
    return call;
  }

  Optional<Integer> num_stages_;
  Optional<Integer> coalesced_width_;
  Optional<Integer> gemm_warp_policy_;
  Optional<Integer> eviction_policy_;
  Optional<String> prefer_instruction_;
  Optional<Bool> disable_tma_;
  int parallel_depth_ = 0;
};

} // namespace

tvm::transform::Pass ApplyScheduleConfig() {
  auto pass_func = [](PrimFunc func, const IRModule &mod,
                      tvm::transform::PassContext ctx) -> PrimFunc {
    return ScheduleConfigApplier(ctx).Rewrite(std::move(func));
  };
  return tirx::transform::CreatePrimFuncPass(pass_func, 0,
                                             "tl.ApplyScheduleConfig", {});
}

TVM_FFI_STATIC_INIT_BLOCK() {
  reflection::GlobalDef().def("tl.cuda.transform.ApplyScheduleConfig",
                              ApplyScheduleConfig);
}

} // namespace tl
} // namespace tvm
