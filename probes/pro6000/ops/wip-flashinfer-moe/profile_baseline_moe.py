import torch
from flashinfer.fused_moe import cutlass_fused_moe
from flashinfer.tllm_enums import ActivationType

torch.manual_seed(0)
device = "cuda"

# Test baseline cutlass_fused_moe (BF16) and profile the 5 prologue kernels via torch.profiler
for num_experts in [64, 256]:
    for num_tokens in [64, 512, 2048, 4096]:
        top_k = 8
        hidden_size = 5120
        inter_size = 1536
        x = torch.randn(num_tokens, hidden_size, dtype=torch.bfloat16, device=device)
        # Balanced random top-k experts without replacement
        scores = torch.rand(num_tokens, num_experts, device=device)
        topk_vals, topk_ids = torch.topk(scores, top_k, dim=-1)
        topk_ids = topk_ids.to(torch.int32).contiguous()
        topk_scales = torch.softmax(topk_vals, dim=-1).to(torch.float32).contiguous()
        # Allocate weights only once per num_experts? Keep modest inter_size=512 if memory high
        w1 = torch.randn(num_experts, 2 * inter_size, hidden_size, dtype=torch.bfloat16, device=device) * 0.02
        w2 = torch.randn(num_experts, hidden_size, inter_size, dtype=torch.bfloat16, device=device) * 0.02

        # Warmup
        for _ in range(3):
            out = cutlass_fused_moe(
                input=x,
                token_selected_experts=topk_ids,
                token_final_scales=topk_scales,
                fc1_expert_weights=w1,
                fc2_expert_weights=w2,
                output_dtype=torch.bfloat16,
                quant_scales=[],
                activation_type=ActivationType.Swiglu,
            )
        torch.cuda.synchronize()

        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
            for _ in range(5):
                out = cutlass_fused_moe(
                    input=x,
                    token_selected_experts=topk_ids,
                    token_final_scales=topk_scales,
                    fc1_expert_weights=w1,
                    fc2_expert_weights=w2,
                    output_dtype=torch.bfloat16,
                    quant_scales=[],
                    activation_type=ActivationType.Swiglu,
                )
            torch.cuda.synchronize()

        events = prof.key_averages()
        total_us = 0.0
        prologue_us = 0.0
        parts = {}
        keys = ["blockExpertPrefixSum", "globalExpertPrefixSum", "mergeExpertPrefixSum",
                "fusedBuildExpertMaps", "expandInputRows", "computeStridesTma"]
        for ev in events:
            t_us = ev.device_time_total / 5.0
            total_us += t_us
            for k in keys:
                if k in ev.key:
                    parts[k] = parts.get(k, 0.0) + t_us
                    prologue_us += t_us
                    break
        print(f"E={num_experts:3d} T={num_tokens:4d} total={total_us:8.2f}us prologue={prologue_us:7.2f}us ({100*prologue_us/max(total_us,1e-9):5.1f}%) | " +
              " ".join(f"{k}={v:.2f}us" for k, v in parts.items()))
        del w1, w2, x, out
        torch.cuda.empty_cache()
