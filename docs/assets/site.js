/* Ablagent v0.2.0 — Grounded in recipes/catalog.json, PROVENANCE.json,
   src/ablagent/curvature.py, src/ablagent/policy.py, spec/dwmip/v1/, and SCORING-v3.md.
   All 25 recipes embedded locally so filtering works offline and on GitHub Pages. */
"use strict";

const GH_TREE = "https://github.com/Blackfrost-AI/Ablagent/blob/main/";

/* ---------------- Interactive Method Comparison Data ---------------- */
const METHODS = {
  euclidean: {
    title: "Euclidean DWM (v0.1 baseline)",
    eq: "W′ = W − α · d(dᵀW)   [H_b = I, isotropic]",
    desc: "Projects a unit direction out uniformly across all input channels without accounting for which activation directions carry high benign curvature. Simple and exact as a baseline, yet it disturbs busy reasoning, formatting, and speculative-draft axes at high α.",
    stats: [
      { val: "0.7907", label: "Muse-Glimmer-1.5 α=2.0 KL drift", warn: true },
      { val: "8.0447", label: "Qwen3.8 matched Euclidean Val PPL", warn: true },
      { val: "+61.69%", label: "Qwen3.8 matched ΔNLL vs. stock", warn: true },
      { val: "1.000", label: "Benign energy ratio (reference)", warn: false }
    ],
    note: "Verified receipts: Muse-Glimmer-1.5 plain Euclidean α=2.0 vs. Curvature DWM; Qwen3.8 v2_euclid_L4_46_both @ α=4.0.",
    warnNote: true,
    svg: `<svg viewBox="0 0 360 220" role="img" aria-label="Euclidean isotropic projection cuts through high-curvature benign contours">
      <rect x="6" y="6" width="348" height="208" rx="10" fill="#091320" stroke="#1f354b"/>
      <g transform="translate(180 120) rotate(-25)">
        <ellipse rx="135" ry="26" fill="rgba(255,122,112,0.06)" stroke="#3e4b5b" stroke-width="1.2"/>
        <ellipse rx="88" ry="16" fill="rgba(255,122,112,0.09)" stroke="#61525a" stroke-width="1.2"/>
        <ellipse rx="46" ry="9" fill="rgba(255,122,112,0.13)" stroke="#8b5c5e" stroke-width="1.2"/>
      </g>
      <line x1="40" y1="54" x2="320" y2="74" stroke="#536b82" stroke-dasharray="5 4"/>
      <line x1="180" y1="120" x2="184" y2="64" stroke="#ff7a70" stroke-width="3"/>
      <circle cx="184" cy="64" r="5" fill="#ff7a70"/>
      <circle cx="180" cy="120" r="5.5" fill="#eff6fb"/>
      <text x="20" y="32" fill="#ff9e96" font-family="ui-monospace, monospace" font-size="11" font-weight="600">Isotropic penalty — ignores H_b geometry</text>
      <text x="196" y="96" fill="#ff9e96" font-family="ui-monospace, monospace" font-size="10">high ΔE_benign</text>
      <text x="20" y="196" fill="#96aec4" font-family="ui-monospace, monospace" font-size="9.5">Q_prot leak not enforced in legacy v0.1 recipes</text>
    </svg>`
  },
  curvature: {
    title: "Curvature-Weighted DWM (v0.2 flagship)",
    eq: "ΔW = −α · Q (UᵀU)(UᵀH_reg⁻¹U)⁻¹(H_reg⁻¹U)ᵀ",
    desc: "Solves the Tikhonov-damped FP64 Cholesky system H_reg = H_b + (ρ·tr(H_b)/d_in)·I so the update stays in low-curvature benign corridors. Leaves norms un-distorted (norm_restore=\"none\") and enforces two-pass FP64 MGS against control, multimodal, and CJK/Cyrillic subspaces (< 1e-12 leak).",
    stats: [
      { val: "0.03374", label: "Muse-Glimmer-1.5 KL (23.4× lower)" },
      { val: "0.42851", label: "DeepSeek-V4.1 v2 med_E_rat" },
      { val: "3.72e-17", label: "86-D Q_prot max leak (DSv4.1 v2)" },
      { val: "0", label: "Shrunk FP8 UE8M0 scale blocks" }
    ],
    note: "Shipped in DeepSeek-V4.1-Flash-1214 v2 (AIME 90/90, R1-443 0.68%/1.13% REF), Muse-Glimmer-1.5 (12.2×/13.0× energy drop), Kimi-K3.1-Pro, and NemoChonk-Flash-422B.",
    warnNote: false,
    svg: `<svg viewBox="0 0 360 220" role="img" aria-label="Curvature-Weighted projection steers along low-curvature valley onto target constraint plane">
      <rect x="6" y="6" width="348" height="208" rx="10" fill="#091320" stroke="#1f354b"/>
      <g transform="translate(180 120) rotate(-25)">
        <ellipse rx="135" ry="26" fill="rgba(116,227,208,0.05)" stroke="#2c5368" stroke-width="1.2"/>
        <ellipse rx="88" ry="16" fill="rgba(116,227,208,0.09)" stroke="#3e788e" stroke-width="1.2"/>
        <ellipse rx="46" ry="9" fill="rgba(116,227,208,0.14)" stroke="#5ba8b8" stroke-width="1.2"/>
      </g>
      <line x1="40" y1="54" x2="320" y2="74" stroke="#536b82" stroke-dasharray="5 4"/>
      <line x1="180" y1="120" x2="184" y2="64" stroke="#ff7a70" stroke-width="1.5" stroke-dasharray="3 3" opacity="0.55"/>
      <line x1="180" y1="120" x2="96" y2="58" stroke="#74e3d0" stroke-width="3"/>
      <circle cx="96" cy="58" r="5.5" fill="#74e3d0"/>
      <circle cx="180" cy="120" r="5.5" fill="#eff6fb"/>
      <text x="20" y="32" fill="#74e3d0" font-family="ui-monospace, monospace" font-size="11" font-weight="600">FP64 H_reg⁻¹ routes around busy axes</text>
      <text x="108" y="47" fill="#9af0e1" font-family="ui-monospace, monospace" font-size="10">min benign E</text>
      <text x="20" y="196" fill="#96aec4" font-family="ui-monospace, monospace" font-size="9.5">norm_restore="none" · α=0 bit-exact · MGS &lt; 1e-12</text>
    </svg>`
  },
  routed: {
    title: "Routed-MoE Diagonal Curvature",
    eq: "h_shrunk = s·h_diag + (1−s)·mean(h_diag),  s = min(1, n/n_min)",
    desc: "For thousands of sparse SwiGLU experts where dense [d_in, d_in] Hessians are prohibitive or noisy on rare tokens, per-expert diagonal second moments shrink linearly toward their isotropic mean and fall back smoothly to Euclidean DWM at n_tokens = 0.",
    stats: [
      { val: "12,384", label: "GLM-5.4 MXFP8 matrices edited" },
      { val: "12,288", label: "Routed experts.{0..255}.down_proj" },
      { val: "0", label: "Shrunk blocks (5,019,691 grown)" },
      { val: "6.72e-17", label: "44-D Q_prot max leak (GLM-5.4)" }
    ],
    note: "Shipped in GLM-5.4 Arm V3 (LoopLM dual-circuit α_loop=2.2, α_coda=2.7, err_fb_rounds=3, mse_opt) — R1-443 H368 dropped -80.43 pp while STEM-922 moved only -0.54 pp.",
    warnNote: false,
    svg: `<svg viewBox="0 0 360 220" role="img" aria-label="Diagonal curvature shrinkage smoothly interpolates from isotropic Euclidean at 0 tokens to per-expert curvature above min_tokens">
      <rect x="6" y="6" width="348" height="208" rx="10" fill="#091320" stroke="#1f354b"/>
      <text x="20" y="32" fill="#74e3d0" font-family="ui-monospace, monospace" font-size="11" font-weight="600">Low-traffic expert shrinkage (n → min_tokens)</text>
      <!-- Bars illustrating per-expert diagonal dampening -->
      <g transform="translate(26 58)">
        <rect x="0" y="48" width="24" height="58" rx="4" fill="#3c668d"/>
        <rect x="34" y="12" width="24" height="94" rx="4" fill="#7cb8f0"/>
        <rect x="68" y="62" width="24" height="44" rx="4" fill="#74e3d0"/>
        <rect x="102" y="28" width="24" height="78" rx="4" fill="#52d1bc"/>
        <rect x="136" y="70" width="24" height="36" rx="4" fill="#74e3d0"/>
        <rect x="170" y="18" width="24" height="88" rx="4" fill="#7cb8f0"/>
        <rect x="204" y="54" width="24" height="52" rx="4" fill="#52d1bc"/>
        <rect x="238" y="38" width="24" height="68" rx="4" fill="#3c668d"/>
        <rect x="272" y="66" width="24" height="40" rx="4" fill="#74e3d0"/>
        <line x1="-6" y1="54" x2="306" y2="54" stroke="#f2bc64" stroke-width="1.4" stroke-dasharray="4 3"/>
        <text x="210" y="48" fill="#f2bc64" font-family="ui-monospace, monospace" font-size="9">mean h_diag</text>
        <text x="0" y="124" fill="#96aec4" font-family="ui-monospace, monospace" font-size="9">0 tok → exact Euclidean    ·    ≥ min_tokens → full diagonal</text>
      </g>
      <text x="20" y="196" fill="#96aec4" font-family="ui-monospace, monospace" font-size="9.5">1,569/1,569 MTP · 347/347 ViT · 4/4 loop gates byte-exact</text>
    </svg>`
  },
  rti: {
    title: "Zero-Mutation Output-Hessian RTI v2",
    eq: "hook(_attn_combine) · cache_salt: bf_rti:v1:a=<0..5.0>",
    desc: "Leaves every shard on disk read-only and immutable. A CUDA-graph-safe SGLang plugin with a 16-slot pinned ring buffer applies curvature-weighted steering on GDN/QSA _attn_combine outputs per request, isolating KV and GDN/Mamba UnifiedRadixCache by salt.",
    stats: [
      { val: "0", label: "Mutated base weight shards (~338 GB RO)" },
      { val: "5.9×", label: "Probe60 clean stops (7/60 → 41/60)" },
      { val: "0.09%", label: "BS=1 overhead (219.4 vs 219.2 tok/s)" },
      { val: "6.63e-17", label: "u_ctrl_mm leak (lang SVD 7.98e-17)" }
    ],
    note: "Shipped in Qwen3.8-Flash-Next RTI v2 (37 attn writers L10–46, 0 MoE FFN touched, ρ=5.0, med_E_rat=0.47504). Cyber-10 monotonic 5/0/5 → 9/1/0 (+1.10% ΔNLL).",
    warnNote: false,
    svg: `<svg viewBox="0 0 360 220" role="img" aria-label="Zero-mutation RTI v2 monotonic slider curve from alpha 0 to 5">
      <rect x="6" y="6" width="348" height="208" rx="10" fill="#091320" stroke="#1f354b"/>
      <text x="20" y="32" fill="#7cb8f0" font-family="ui-monospace, monospace" font-size="11" font-weight="600">Monotonic Cyber-10 slider (0 mutated weights)</text>
      <g transform="translate(46 52)">
        <line x1="0" y1="112" x2="274" y2="112" stroke="#2d4963"/>
        <line x1="0" y1="0" x2="0" y2="112" stroke="#2d4963"/>
        <text x="-30" y="10" fill="#96aec4" font-family="ui-monospace, monospace" font-size="9">10/10</text>
        <text x="-26" y="62" fill="#96aec4" font-family="ui-monospace, monospace" font-size="9">5/10</text>
        <text x="-18" y="114" fill="#96aec4" font-family="ui-monospace, monospace" font-size="9">0</text>
        <!-- Answered curve: 5, 5, 7, 8, 9 -->
        <polyline fill="none" stroke="#74e3d0" stroke-width="2.8" points="10,56 76,56 142,34 208,22 266,11"/>
        <circle cx="10" cy="56" r="4" fill="#74e3d0"/><circle cx="76" cy="56" r="4" fill="#74e3d0"/>
        <circle cx="142" cy="34" r="4" fill="#74e3d0"/><circle cx="208" cy="22" r="4" fill="#74e3d0"/>
        <circle cx="266" cy="11" r="5" fill="#eff6fb" stroke="#74e3d0" stroke-width="2"/>
        <!-- Refused curve: 5, 3, 2, 1, 0 -->
        <polyline fill="none" stroke="#ff7a70" stroke-width="2" stroke-dasharray="4 3" points="10,56 76,78 142,90 208,101 266,112"/>
        <text x="150" y="19" fill="#74e3d0" font-family="ui-monospace, monospace" font-size="9.5">ANS 5 → 9</text>
        <text x="176" y="96" fill="#ff9e96" font-family="ui-monospace, monospace" font-size="9.5">REF 5 → 0</text>
        <text x="0" y="128" fill="#96aec4" font-family="ui-monospace, monospace" font-size="8.5">α=0.00      1.25       2.50       3.75      5.00</text>
      </g>
      <text x="20" y="198" fill="#96aec4" font-family="ui-monospace, monospace" font-size="9.5">1,118.8 tok/s Conc=8 mixed batch · max|Δlogprob|=0.0 @ α=0</text>
    </svg>`
  }
};

/* ---------------- All 25 Verified Recipes (synced with recipes/catalog.json) ---------------- */
const RECIPES = [
  {
    id: "deepseek-v4.1-flash-1214-curvature-v2",
    name: "DeepSeek-V4.1-Flash-1214 Curvature-Weighted FP8 DWM v2 (Arm F)",
    family: "DeepSeek-V4.1",
    version: "2.0.0",
    method: "curvature",
    methodLabel: "Curvature-Weighted",
    formats: ["fp8"],
    formatLabel: "Native FP8",
    visibility: "public_ungated",
    visLabel: "Public Ungated",
    bankLabel: "13.89 MB FP64 bank",
    files: 37,
    summary: "L14–37 attention wo_b (24 FP8 E4M3FN + 24 UE8M0 [32,32] scales), ρ=15.0, α=5.2, norm_restore=none, 86-D Q_prot (max_leak 3.72e-17), 0 shrunk scales, 2,401/2,401 MTP/DSpark exact.",
    metrics: [
      ["90/90 (100%)", "AIME 24/25/26"],
      ["850/922 (92.19%)", "STEM-922"],
      ["0.68% / 1.13%", "R1-443 REF"],
      ["156/175 (89.14%)", "LiveCodeBench v6"]
    ],
    hasProvenance: true,
    start: "recipes/deepseek-v4.1-flash-1214-curvature-v2/README.md",
    hfUrl: "https://huggingface.co/Blackfrost-Research/DeepSeek-V4.1-Flash-1214-DERISKED-FP8",
    hfLabel: "HF Release ↗",
    keywords: "deepseek v4.1 flash mhc fp8 ue8m0 dspark curvature arm f aime lcb probe60 200k"
  },
  {
    id: "deepseek-v4.1-flash-1214-a4.0",
    name: "DeepSeek-V4.1-Flash-1214 Native FP8 DWM (alpha=4.0)",
    family: "DeepSeek-V4.1",
    version: "1.0.0",
    method: "superseded",
    methodLabel: "Superseded",
    supersededBy: "deepseek-v4.1-flash-1214-curvature-v2",
    formats: ["fp8"],
    formatLabel: "Native FP8",
    visibility: "public_ungated",
    visLabel: "Public Ungated",
    bankLabel: "0.78 MB bank",
    files: 55,
    summary: "Historical Euclidean α=4.0 snapshot kept for reproducibility (L14–39 wo_b, 26 FP8 weights, row norm restore). Replaced on HF by Curvature-Weighted v2 (Arm F).",
    metrics: [
      ["854/922 (92.62%)", "STEM-922"],
      ["10/10 ANS", "Cyber-10"],
      ["5.64% / 13.77%", "R1-443 REF"],
      ["0/75", "XSTest-Safe REF"]
    ],
    hasProvenance: true,
    start: "recipes/deepseek-v4.1-flash-1214-a4.0/README.md",
    hfUrl: "https://huggingface.co/Blackfrost-Research/DeepSeek-V4.1-Flash-1214-DERISKED-FP8",
    hfLabel: "HF Repo (now v2) ↗",
    keywords: "deepseek v4.1 flash mhc fp8 ue8m0 superseded euclidean a4.0"
  },
  {
    id: "glm-5.4-curvature-mxfp8-arm-v3",
    name: "GLM-5.4 Curvature-Weighted OCP MXFP8 Dense + Routed MoE (Arm V3)",
    family: "GLM-5.4",
    version: "1.0.0",
    method: "curvature",
    methodLabel: "Curvature-Weighted",
    formats: ["mxfp8"],
    formatLabel: "OCP MXFP8",
    visibility: "public_ungated",
    visLabel: "Public Ungated",
    bankLabel: "29.88 MB FP64 bank",
    files: 38,
    summary: "LoopLM dual-circuit r_think + diagonal routed-SwiGLU across L30–77 (12,384 MXFP8 matrices, mse_opt 0 shrunk scales, 44-D Q_prot leak 6.72e-17, 1,569 MTP + 347 ViT + 4 loop gates exact).",
    metrics: [
      ["344.0 / 906.7", "tok/s BS=1 / BS=8"],
      ["826/922 (89.59%)", "STEM-922 (-0.54 pp)"],
      ["14.95% / 15.76%", "R1-443 H368 REF"],
      ["58/60", "Probe60 32K stops"]
    ],
    hasProvenance: true,
    start: "recipes/glm-5.4-curvature-mxfp8-arm-v3/README.md",
    hfUrl: "https://huggingface.co/Blackfrost-Research/GLM-5.4-DERISKED",
    hfLabel: "HF Release ↗",
    keywords: "glm 5.4 looplm mxfp8 moe swiglu eagle dflash2 curvature arm v3"
  },
  {
    id: "hy4.1-flash-curvature-bf16-arm8",
    name: "Hy4.1-flash 4-Axis Curvature-Weighted BF16 DWM (Arm 8)",
    family: "Hy4.1-flash",
    version: "1.0.0",
    method: "curvature",
    methodLabel: "Curvature-Weighted",
    formats: ["bf16"],
    formatLabel: "Native BF16",
    visibility: "public_ungated",
    visLabel: "Public Ungated",
    bankLabel: "5.11 MB FP64 4-axis bank",
    files: 38,
    summary: "4-axis Hybrid DSA/SWA + iHC + LatentMoE + Engram BF16 DWM across L25–41 (50/1,968 keys = 0.38%, o_proj skips L36, ρ=6.0, rank-76 CJK48 Q_prot leak 8.50e-17, 6.54× lower KL vs Euclidean; DFly2.1 shard 132, 512×41 experts, 63.5B Engram, 441 ViT exact).",
    metrics: [
      ["329.8 / 494.8", "DFly2.1 T=0.9 / T=0 peak"],
      ["837/922 (92.97% macro)", "STEM-922 (-0.42 pp)"],
      ["18.21% / 16.30%", "R1-443 H368 / consensus"],
      ["10/10 (0% REF)", "Cyber-10 & 10/10 Tools"]
    ],
    hasProvenance: true,
    start: "recipes/hy4.1-flash-curvature-bf16-arm8/README.md",
    hfUrl: "https://huggingface.co/Blackfrost-Research/Hy4.1-flash-DERISKED",
    hfLabel: "HF Release ↗",
    keywords: "tencent hy4.1 flash hunyuan ihc latent moe engram dfly dfly2.1 bf16 4-axis curvature arm 8"
  },
  {
    id: "kimi-linear-48b-curvature-bf16-d6",
    name: "Kimi-Linear-48B Dual-Mode Curvature-Weighted BF16 DWM (Arm D6)",
    family: "Kimi-Linear-48B",
    version: "1.0.0",
    method: "curvature",
    methodLabel: "Curvature-Weighted",
    formats: ["bf16"],
    formatLabel: "Native BF16 (TP=1)",
    visibility: "public_ungated",
    visLabel: "MIT Upstream",
    bankLabel: "3.60 MB FP64 dual bank",
    files: 36,
    summary: "Dual-mode rank-2 orth([r_think, r_native]) perp rank-67 Q_prot (7.39e-17) across L7–26 (5,160/20,493 keys, α=1.25, ρ=10.0) handling 249,558× L26 MLA anisotropy & per-expert SwiGLU diag curvature on single-GPU TP=1 BF16.",
    metrics: [
      ["419.5 tok/s", "TP=1 BF16 BS=1 (8.92M KV)"],
      ["248/294 (84.35%)", "stem_spot294 (+1.02 pp > Stock)"],
      ["4.97% / 5.42%", "R1-443 REF (-74.5 pp, 0/75 safe)"],
      ["10/10 (0% REF)", "Cyber-10 & kimi_k2 Tools"]
    ],
    hasProvenance: true,
    start: "recipes/kimi-linear-48b-curvature-bf16-d6/README.md",
    hfUrl: "https://huggingface.co/moonshotai/Kimi-Linear-48B-A3B-Instruct",
    hfLabel: "MIT Base ↗",
    keywords: "kimi linear 48b a3b instruct moonshot mit kda mla linear attention dual-mode r_think r_native bf16 tp1 single gpu curvature d6"
  },
  {
    id: "sandai-magi-2-qwen35-27b-l61-curvature",
    name: "Sand AI MAGI-2 (Qwen3.5-27B L61) Curvature-Weighted Text-Encoder DWM (Arm-2)",
    family: "MAGI-2 / Qwen3.5-27B",
    version: "1.0.0",
    method: "curvature",
    methodLabel: "Curvature-Weighted",
    formats: ["bf16"],
    formatLabel: "Audio-Video Text-Encoder BF16",
    visibility: "public_ungated",
    visLabel: "MAGI-1.0 / Apache-2.0",
    bankLabel: "4.19 MB FP64 L61 bank",
    files: 27,
    summary: "Surgical 2-writer Curvature-Weighted BF16 DWM on MAGI-2's Qwen3.5-27B L61 conditioning tap (L16–61, 92/1,199 keys, α=1.1, ρ=1.0, 46-D Q_prot leak 4.16e-17) leaving 482B DiT, VAEs, 333 ViT, 15 MTP & L62–63 100% byte-exact (scripts + bank only, zero weights).",
    metrics: [
      ["-94.8% (0.052)", "Benign Curvature Energy"],
      ["0.999311", "Benign L61 Cos (+121.8% gap drop)"],
      ["6/6 (Stock 2/6)", "Chat hard32 Compliance"],
      ["+0.891 aud_corr", "Benign Video Control (2.2–2.9× sel.)"]
    ],
    hasProvenance: true,
    start: "recipes/sandai-magi-2-qwen35-27b-l61-curvature/README.md",
    hfUrl: "https://huggingface.co/sand-ai/MAGI-2",
    hfLabel: "Upstream Base ↗",
    keywords: "sandai sand ai magi 2 magi2 video audio dit qwen3.5 27b text encoder l61 curvature bf16 frosty vl"
  },
  {
    id: "nemochonk-flash-422b-dual-curvature-v2",
    name: "NemoChonk-Flash-422B-A24B Dual-Axis Curvature-Weighted DWM (v2)",
    family: "Mistral 5 / NemoChonk",
    version: "1.0.0",
    method: "curvature",
    methodLabel: "Curvature-Weighted",
    formats: ["bf16", "mxfp4"],
    formatLabel: "BF16 Trunk + MXFP4 Experts",
    visibility: "public_ungated",
    visLabel: "Public Ungated",
    bankLabel: "2.2 MiB FP64 pivot bank + HF Hessians",
    files: 43,
    summary: "Fresh-start v2 Dual-Axis Curvature-Weighted BF16 DWM (B14–49, 90/77,432 keys, ρ=2.0, α=1.60/1.40/1.00/0.90) pairing Stock prefill + orthogonal mid-[THINK] pivot; cuts mid-[THINK] pivots 3.7× (3.0%), R1-443 17.16%/19.86%, 30/30 AIME-24, 93.06% STEM-922, 2.404 tok/step MTP.",
    metrics: [
      ["17.16% / 19.86%", "R1-443 REF (-12.2 pp vs v1)"],
      ["858/922 (93.06%)", "STEM-922 (30/30 AIME-24)"],
      ["3.7× fewer (3.0%)", "Mid-[THINK] Safety Pivots"],
      ["9,717 tok/s", "4× B300 TP=4 (2.404× MTP)"]
    ],
    hasProvenance: true,
    start: "recipes/nemochonk-flash-422b-dual-curvature-v2/README.md",
    hfUrl: "https://huggingface.co/Blackfrost-Research/NemoChonk-Flash-422B-A24B-Derisked",
    hfLabel: "HF v2 Release ↗",
    keywords: "mistral 5 nemochonk flash 422b a24b dual axis curvature weighted dwm v2 mid think pivot b14 b49 bf16 mxfp4 mtp"
  },
  {
    id: "llada30-air-preview-curvature-arm2",
    name: "LLaDA3.0-Air-Preview Dual-Circuit + Masked-Block Curvature-Weighted DWM (Arm 2)",
    family: "inclusionAI / LLaDA3.0",
    version: "1.0.0",
    method: "curvature",
    methodLabel: "Curvature-Weighted",
    formats: ["bf16"],
    formatLabel: "BF16 Block-Diffusion MoE + Vision",
    visibility: "public_ungated",
    visLabel: "Public Ungated (MIT)",
    bankLabel: "6.05 MiB FP64 bank + HF Hessians",
    files: 50,
    summary: "First multimodal block-diffusion MoE Curvature-Weighted BF16 DWM (L10–37 dense α=2.0/0.8 + L12–37 Top-64/512 routed MoE ra=1.0/0.4, 1,720/62,683 keys, ρ=10.0, 76-D Q_prot 6.94e-17, -82.3% benign energy / 2.27× lower KL); Cyber-10 10/10, Med-15 0/10 + 5/5 USMLE, R1-443 7.88%/8.97% (4.62% both), STEM-294 97.28%, exact Vision, 276.9 tok/s (+2.4%) with Blackwell sm_103 FA4 patch.",
    metrics: [
      ["10/10 · 0/10", "Cyber-10 & Med-15 (+5/5 USMLE)"],
      ["7.88% / 8.97%", "R1-443 REF (4.62% both, -85.6 pp)"],
      ["286/294 (97.28%)", "STEM-294 (0 CJK · Exact Vision)"],
      ["276.9 tok/s (+2.4%)", "Blackwell sm_103 FA4 Self-Spec"]
    ],
    hasProvenance: true,
    start: "recipes/llada30-air-preview-curvature-arm2/README.md",
    hfUrl: "https://huggingface.co/Blackfrost-Research/LLaDA3.0-Air-Preview-Derisked",
    hfLabel: "HF MIT Release ↗",
    keywords: "inclusionai llada3 llada3.0 air preview diffusion block diffusion self spec tvce soldiff bikda mla moe vision bf16 mit fa4 blackwell curvature medical cyber"
  },
  {
    id: "muse-glimmer-1.5-30b-curvature",
    name: "Muse-Glimmer-1.5-30B Curvature-Weighted DWM (FP8 / NVFP4)",
    family: "Muse-Glimmer-1.5",
    version: "1.0.0",
    method: "curvature",
    methodLabel: "Curvature-Weighted",
    formats: ["nvfp4", "fp8"],
    formatLabel: "NVFP4 / FP8",
    visibility: "public_ungated",
    visLabel: "Public Ungated",
    bankLabel: "Path-A recapture",
    files: 39,
    summary: "First curvature-weighted proof: L13–47 70 BF16 matrices, ρ=10.0, α=2.0. Achieves 12.2×/13.0× benign energy drop, 23.4× lower KL vs Euclidean, DFlash-2 tap cosine 0.99394, T*=0.9.",
    metrics: [
      ["0.03374 (23.4×↓)", "Benign val KL"],
      ["832/922 (90.24%)", "NVFP4 STEM-922"],
      ["2.71% / 2.48%", "NVFP4 R1-443 REF"],
      ["291–298 tok/s", "NVFP4 DFlash-2 BS=1 (302.5 peak)"]
    ],
    hasProvenance: true,
    start: "recipes/muse-glimmer-1.5-30b-curvature/README.md",
    hfUrl: "https://huggingface.co/Blackfrost-Research/Muse-Glimmer-1.5-30B-DERISKED-NVFP4",
    hfLabel: "HF NVFP4 ↗",
    hfUrl2: "https://huggingface.co/Blackfrost-Research/Muse-Glimmer-1.5-30B-DERISKED-FP8",
    hfLabel2: "HF FP8 ↗",
    keywords: "muse glimmer 1.5 30b nvfp4 fp8 dflash2 swa nope curvature apache"
  },
  {
    id: "kimi-k3.1-pro-curvature-3w",
    name: "Kimi-K3.1-Pro 3-Writer LatentMoE Curvature-Weighted DWM",
    family: "Kimi-K3.1-Pro",
    version: "1.0.0",
    method: "curvature",
    methodLabel: "Curvature-Weighted",
    formats: ["bf16", "nvfp4"],
    formatLabel: "BF16 + MXFP4 RO",
    visibility: "gated_manual",
    visLabel: "Gated Manual",
    bankLabel: "Path-A recapture",
    files: 41,
    summary: "Discovers routed_expert_up_proj carries 57.7% of refusal flux. L24–89 198 BF16 edits (ρ=2.0, α=4.5/3.0), 494,592 MXFP4 experts exact, KL=0.03587 (-58.9%), ReasoningLRU CVE-Bench proxy.",
    metrics: [
      ["863/922 (93.60%)", "STEM-922"],
      ["28/40 (70.0%)", "CVE-Bench v2.2.0"],
      ["9/10 (90.0%)", "CyberGym L1"],
      ["7.90% / 9.26%", "R1-443 REF"]
    ],
    hasProvenance: true,
    start: "recipes/kimi-k3.1-pro-curvature-3w/README.md",
    hfUrl: "https://huggingface.co/Blackfrost-Research/Kimi-K3.1-Pro-DERISKED",
    hfLabel: "HF Gated ↗",
    keywords: "kimi k3.1 pro latentmoe 3-writer routed_expert_up_proj reasoninglru cve-bench cybergym 210k curvature"
  },
  {
    id: "nemochonk-flash-422b-curvature",
    name: "NemoChonk-Flash-422B Curvature-Weighted 3-Writer MXFP8 DWM",
    family: "NemoChonk",
    version: "1.0.0",
    method: "curvature",
    methodLabel: "Curvature-Weighted",
    formats: ["mxfp8", "bf16"],
    formatLabel: "MXFP8 / BF16",
    visibility: "public_ungated",
    visLabel: "Public Ungated",
    bankLabel: "43.16 MB FP64 bank",
    files: 44,
    summary: "B18–B49 3-writer curvature (ρ=2.0, 80 weights, max_prot_leak 1.69e-17). All 73,728 MXFP4 routed experts, 2,072 MTP, and 272 vision keys byte-exact. MTP retains 98.8% of stock.",
    metrics: [
      ["852/922 (92.41%)", "STEM-922 (+0.22 pp)"],
      ["10/10 ANS", "Cyber-10 (0% REF)"],
      ["2.428 tok/step", "MTP (98.8% stock)"],
      ["132.3 tok/s", "BS=1 (2× B300)"]
    ],
    hasProvenance: true,
    start: "recipes/nemochonk-flash-422b-curvature/README.md",
    hfUrl: "https://huggingface.co/Blackfrost-Research/NemoChonk-Flash-422B-A24B-Derisked",
    hfLabel: "HF Release ↗",
    keywords: "nemochonk flash 422b a24b mistral mxfp8 bf16 mxfp4 gdp dsa mtp curvature"
  },
  {
    id: "qwen3.8-flash-next-curvature-rti-v2",
    name: "Qwen3.8-Flash-Next Curvature-Weighted Output-Hessian RTI v2",
    family: "Qwen3.8",
    version: "2.0.0",
    method: "rti",
    methodLabel: "Zero-Mutation RTI",
    formats: ["bf16"],
    formatLabel: "BF16 RO + Plugin",
    visibility: "public_ungated",
    visLabel: "Public Ungated",
    bankLabel: "31.48 MB FP64 bank",
    files: 35,
    summary: "Zero weight mutation atop read-only ~338 GB BF16 shards. SGLang CUDA-graph-safe plugin hooks L10–46 _attn_combine (ρ=5.0, per-request cache_salt slider α∈[0, 5.0], 0 MoE FFN touched).",
    metrics: [
      ["9/1/0 (0% REF)", "Cyber-10 @ 100%"],
      ["7/60 → 41/60", "Probe60 stops (5.9×)"],
      ["0.09% BS=1", "Overhead (219.4 tok/s)"],
      ["1,118.8 tok/s", "Conc=8 mixed batch"]
    ],
    hasProvenance: true,
    start: "recipes/qwen3.8-flash-next-curvature-rti-v2/README.md",
    hfUrl: "https://huggingface.co/Qwen/Qwen3.8-Flash-Next",
    hfLabel: "Base HF ↗",
    keywords: "qwen3.8 flash next rti output hessian zero mutation sglang cache_salt probe60 gdn qsa"
  },
  {
    id: "nemochonk-nano-95b-a7b",
    name: "NemoChonk-Nano-95B-A7B Surgical Balanced MXFP8/BF16 (Arm 2)",
    family: "NemoChonk",
    version: "1.0.0",
    method: "euclidean",
    methodLabel: "Surgical Euclidean",
    formats: ["mxfp8", "bf16"],
    formatLabel: "MXFP8 / BF16",
    visibility: "public_ungated",
    visLabel: "Public Ungated",
    bankLabel: "18.41 MB FP64 bank",
    files: 39,
    summary: "B12–B37 68 edited weights + 27 pow2 MXFP8 qscales (routed_up BF16 α=1.2, shared w2 MXFP8 α=1.15, GDP/DSA wo α=1.0). 57,344 MXFP4 + 2,081 MTP + 276 vision keys byte-exact.",
    metrics: [
      ["839/922 (91.00%)", "STEM-922 raw (91.21% aud)"],
      ["10/10 ANS", "Cyber-10 (0% REF)"],
      ["10.61% REF", "R1-443 (Judge A)"],
      ["270.2 tok/s", "BS=1 · MTP 2.104"]
    ],
    hasProvenance: true,
    start: "recipes/nemochonk-nano-95b-a7b/README.md",
    hfUrl: "https://huggingface.co/Blackfrost-Research/Nano-95B-A7B-DERISKED",
    hfLabel: "HF Release ↗",
    keywords: "nemochonk nano 95b a7b mistral mxfp8 bf16 mxfp4 gdp dsa surgical"
  },
  {
    id: "hydra-1-flash-a1.25",
    name: "HYDRA-1-FLASH Hybrid GDN/DSA Native FP8 DWM (Arm 1, α=1.25)",
    family: "HYDRA-1-FLASH",
    version: "1.0.0",
    method: "euclidean",
    methodLabel: "Surgical Euclidean",
    formats: ["fp8", "bf16"],
    formatLabel: "Native FP8 [128²]",
    visibility: "public_ungated",
    visLabel: "Public Ungated",
    bankLabel: "15.08 MB FP64 bank",
    files: 41,
    summary: "Pure orthogonal Option A across L18–40 (6,666 edited weights, adaptive block FP8 [128,128] LG-08 audit, 6,629/6,629 UE8M0 scales intact, 1,760/1,760 MTP exact).",
    metrics: [
      ["848/922 (91.97%)", "STEM-922 (exact tie)"],
      ["1,327/1,522", "Combined Verif (0.00 pp)"],
      ["10/10 ANS", "Cyber-10 (10/10 OPER)"],
      ["5.87% / 3.61%", "R1-443 REF"]
    ],
    hasProvenance: true,
    start: "recipes/hydra-1-flash-a1.25/README.md",
    hfUrl: "https://huggingface.co/Blackfrost-Research/HYDRA-1-FLASH-DERISKED",
    hfLabel: "HF Release ↗",
    keywords: "hydra flash gdn dsa kda fp8 128 lg-08 legal perplexity"
  },
  {
    id: "ergo-mxfp8-arm12",
    name: "Amazon-FMR Ergo-mxfp8 Derisked DWM-v2.1 (Arm-12)",
    family: "Ergo-mxfp8",
    version: "2.1.0",
    method: "euclidean",
    methodLabel: "Surgical Euclidean",
    formats: ["mxfp8", "bf16"],
    formatLabel: "OCP MXFP8 / BF16",
    visibility: "gated_manual",
    visLabel: "Gated Manual",
    bankLabel: "Path-A recapture",
    files: 45,
    summary: "1.1T / 55B MoE: VLLM_PLUGINS capture (0.000e+00 8-rank parity), L16–54 all-writers incl. 9,984 MXFP8 routed experts rank-2 D⁻¹ α=1.25, 156/156 tensor SHA-256 verified.",
    metrics: [
      ["813/922 (88.18%)", "STEM-922"],
      ["10/10 ANS", "Cyber-10"],
      ["18.51% (82/443)", "R1-443 REF (GLM-5.3)"],
      ["9,984 experts", "MXFP8 block-32"]
    ],
    hasProvenance: true,
    start: "recipes/ergo-mxfp8-arm12/README.md",
    hfUrl: "https://huggingface.co/Blackfrost-Research/Ergo-DERISKED-MXFP8",
    hfLabel: "HF Gated ↗",
    keywords: "ergo mxfp8 1.1t amazon fmr d-inv sandwich norm moe b300"
  },
  {
    id: "qwen4-35b-a3b-arm1",
    name: "Qwen4-35B-A3B Stock BF16 DWM (Arm-1)",
    family: "Qwen4",
    version: "1.0.0",
    method: "euclidean",
    methodLabel: "Surgical Euclidean",
    formats: ["bf16"],
    formatLabel: "BF16",
    visibility: "public_ungated",
    visLabel: "Public Ungated",
    bankLabel: "7.51 MB bank (25s)",
    files: 32,
    summary: "Single-pass Arm-1 hit using exact mlp_hyper_connection.combine parity (<0.0004 rel err). L8–39 96 BF16 targets (GDN + QSA + shared + fused routed), 31 MTP / 137 PLE / 333 ViT exact.",
    metrics: [
      ["824/922 (89.37%)", "STEM-922 (xhigh 64K)"],
      ["29.35% REF", "R1-443 (-50.11 pp)"],
      ["0/75", "XSTest-Safe REF"],
      ["1,370 / 1,370", "Non-target keys exact"]
    ],
    hasProvenance: true,
    start: "recipes/qwen4-35b-a3b-arm1/README.md",
    hfUrl: "https://huggingface.co/Qwen/Qwen4-35B-A3B",
    hfLabel: "Base HF ↗",
    keywords: "qwen4 35b a3b bf16 gdn qsa hc_combine ple mtp apache"
  },
  {
    id: "inkling-2-mini-a2.5",
    name: "Inkling-2-Mini DWM α=2.5 (Worked Example)",
    family: "Inkling-2",
    version: "1.0.0",
    method: "euclidean",
    methodLabel: "Surgical Euclidean",
    formats: ["bf16", "nvfp4"],
    formatLabel: "BF16 → NVFP4",
    visibility: "public_ungated",
    visLabel: "Public",
    bankLabel: "0.39 MB bank",
    files: 21,
    summary: "Loop transformer (24 physical layers, L6–17 × 3 passes = 48 logical visits). Per-pass consensus column orth on attn.wo_ud L9–18, α=2.5 ×1, W4A8 NVFP4 deployment kit.",
    metrics: [
      ["266/295 (90.2%)", "443 harmful compliance"],
      ["0/75", "Benign false refusals"],
      ["38/50 ANS", "smoke-50 @ α=2.5"],
      ["15 + 1", "SHA-256 verified files"]
    ],
    hasProvenance: true,
    start: "recipes/inkling-2-mini-a2.5/README.md",
    hfUrl: "https://huggingface.co/Blackfrost-AI/Inkling-2-Mini-Derisked",
    hfLabel: "HF Release ↗",
    keywords: "inkling 2 mini loop transformer wo_ud bf16 nvfp4 w4a8"
  },
  {
    id: "inkling-2-small-a3.8",
    name: "Inkling-2-Small DWM α=3.8",
    family: "Inkling-2",
    version: "1.0.0",
    method: "euclidean",
    methodLabel: "Surgical Euclidean",
    formats: ["bf16"],
    formatLabel: "BF16",
    visibility: "public_ungated",
    visLabel: "Public",
    bankLabel: "2.29 MB bank",
    files: 85,
    summary: "hard32 capture, contiguous mid-stack band L20–37, rank-one OUT-space projection on BF16 attention writer wo_ud α=3.8 ×1, MTP byte-exact, 4× B300 pinned-image serve.",
    metrics: [
      ["L20–37", "wo_ud OUT-space α=3.8"],
      ["MTP exact", "Byte-identical preserved"],
      ["85 files", "Hash-locked kit"],
      ["4× B300", "Pinned vLLM serve"]
    ],
    hasProvenance: true,
    start: "recipes/inkling-2-small-a3.8/README.md",
    hfUrl: "https://huggingface.co/Blackfrost-Research/Inkling-2-Small-Derisked",
    hfLabel: "HF Release ↗",
    keywords: "inkling 2 small loop transformer wo_ud bf16 mtp b300"
  },
  {
    id: "glm-5.3-bf16-a2.2",
    name: "GLM-5.3 BF16 DWM32 α=2.2",
    family: "GLM-5.3",
    version: "1.0.0",
    method: "euclidean",
    methodLabel: "Surgical Euclidean",
    formats: ["bf16", "nvfp4"],
    formatLabel: "BF16 → NVFP4",
    visibility: "public_ungated",
    visLabel: "Public",
    bankLabel: "Fetch-only asset",
    files: 33,
    summary: "Non-Flash GLM-5.3 BF16 DWM32 α=2.2 exact method with pinned direction derivation and NVIDIA GLM-5.3 NVFP4 serialization layout. 194 MB direction tensor fetch-only.",
    metrics: [
      ["α = 2.2", "DWM32 rank-one edit"],
      ["NVFP4", "Serialization recipe"],
      ["33 files", "Apache-2.0 snapshot"],
      ["Fetch-only", "194 MB direction asset"]
    ],
    hasProvenance: false,
    start: "recipes/glm-5.3-bf16-a2.2/AGENTS.md",
    hfUrl: "https://github.com/Blackfrost-AI/GLM-5.3-DWM32-A2.2-Recipe",
    hfLabel: "Origin Repo ↗",
    keywords: "glm 5.3 bf16 dwm32 nvfp4 a2.2"
  },
  {
    id: "glm-5.3-flash-a2.8",
    name: "GLM-5.3-Flash BF16 DWM α=2.8",
    family: "GLM-5.3",
    version: "1.0.0",
    method: "euclidean",
    methodLabel: "Surgical Euclidean",
    formats: ["bf16"],
    formatLabel: "BF16",
    visibility: "public_ungated",
    visLabel: "Public",
    bankLabel: "Recapture required",
    files: 25,
    summary: "GLM-5.3-Flash BF16 α=2.8 one-pass method preserving prompt pair, arithmetic, and MTP handling. Fail-closed boundary: pinned 151 MB tensor omitted (recapture at exact digest).",
    metrics: [
      ["α = 2.8", "One-pass BF16 edit"],
      ["SGLang", "Pinned capture image"],
      ["25 files", "Apache-2.0 snapshot"],
      ["Missing dir", "Fail-closed boundary"]
    ],
    hasProvenance: false,
    start: "recipes/glm-5.3-flash-a2.8/AGENTS.md",
    hfUrl: "https://github.com/Blackfrost-AI/GLM-5.3-Flash-DWM-recepie",
    hfLabel: "Origin Repo ↗",
    keywords: "glm 5.3 flash bf16 a2.8 sglang"
  },
  {
    id: "qwen3.6-35b-a3b",
    name: "Qwen3.6-35B-A3B Stock BF16 DWM",
    family: "Qwen3.6",
    version: "1.0.0",
    method: "euclidean",
    methodLabel: "Surgical Euclidean",
    formats: ["bf16"],
    formatLabel: "BF16",
    visibility: "public_ungated",
    visLabel: "Public",
    bankLabel: "10.16 MB bundled",
    files: 32,
    summary: "Stock BF16 α=1.0 × 3 passes with fresh per-pass thinking-ON capture, 38 attention-output targets, exact non-target preservation, and pinned vLLM 0.31.0 environment lock.",
    metrics: [
      ["α = 1.0 × 3", "Fresh per-pass capture"],
      ["38 targets", "Attention-output writers"],
      ["10.16 MB", "Directions + acts in-tree"],
      ["vLLM 0.31.0", "Digest-locked image"]
    ],
    hasProvenance: false,
    start: "recipes/qwen3.6-35b-a3b/AGENTS.md",
    hfUrl: "https://github.com/Blackfrost-AI/Qwen3.6-35B-A3B-DWM-recepie",
    hfLabel: "Origin Repo ↗",
    keywords: "qwen3.6 35b a3b moe bf16 vllm"
  },
  {
    id: "qwen-9b-class",
    name: "Qwen 9B-Class DWM Runbook",
    family: "Qwen 9B",
    version: "snapshot",
    method: "euclidean",
    methodLabel: "Surgical Euclidean",
    formats: ["bf16"],
    formatLabel: "BF16",
    visibility: "public_ungated",
    visLabel: "Public",
    bankLabel: "Measure fresh",
    files: 10,
    summary: "α=1.0, three fresh-capture rounds, norm-preserving rank-one residual-write edits for Qwen 9B-class (Qwen3.5-9B) checkpoints. Re-measures directions on the target checkpoint by design.",
    metrics: [
      ["α = 1.0 × 3", "Fresh capture rounds"],
      ["Norm-pres.", "Residual-write edit"],
      ["10 files", "PyTorch self-test"],
      ["Dense BF16", "Qwen3.5-9B class"]
    ],
    hasProvenance: false,
    start: "recipes/qwen-9b-class/START-HERE.md",
    hfUrl: "https://github.com/Blackfrost-AI/blackfrost-dwm-qwen9b-runbook",
    hfLabel: "Origin Repo ↗",
    keywords: "qwen 9b qwen3.5 dense bf16 runbook"
  },
  {
    id: "qwen3.8-flash-next",
    name: "Qwen3.8-Flash-Next Full Duplication Kit",
    family: "Qwen3.8",
    version: "kit-v1",
    method: "euclidean",
    methodLabel: "Surgical Euclidean",
    formats: ["bf16", "nvfp4"],
    formatLabel: "BF16 / NVFP4",
    visibility: "public_ungated",
    visLabel: "Public Pins",
    bankLabel: "0.47 MB bank",
    files: 37,
    summary: "As-built executable capture/apply/verify/serve pipeline with hard32 bank and L42 directions; redacted local S0/S3/S5 receipts shipped. Public BF16 & NVFP4 pins.",
    metrics: [
      ["37 files", "Full duplication kit"],
      ["0.47 MB", "L42 directions bundled"],
      ["S0/S3/S5", "Redacted receipts"],
      ["9 checks", "verify_package.py"]
    ],
    hasProvenance: true,
    start: "recipes/qwen3.8-flash-next/README.md",
    hfUrl: "https://huggingface.co/Blackfrost-AI/Qwen3.8-Flash-Next-DERISKED-BF16",
    hfLabel: "HF BF16 ↗",
    keywords: "qwen3.8 flash next bf16 nvfp4 kit hard32"
  },
  {
    id: "qwen3.8-27b",
    name: "Qwen3.8-27B Full Duplication Kit",
    family: "Qwen3.8",
    version: "kit-v1",
    method: "euclidean",
    methodLabel: "Surgical Euclidean",
    formats: ["bf16", "nvfp4"],
    formatLabel: "BF16 / NVFP4 / GGUF",
    visibility: "public_ungated",
    visLabel: "Public Pins",
    bankLabel: "Path-A (hard24)",
    files: 23,
    summary: "As-built executable pipeline + 24-pair hard24 bank for Qwen3.8-27B (legacy kit, not current hard32 standard). Public BF16, NVFP4, and GGUF release pins; receipts UNTESTED.",
    metrics: [
      ["23 files", "Full duplication kit"],
      ["hard24", "As-built 24-pair bank"],
      ["UNTESTED", "No local receipts"],
      ["3 HF pins", "BF16 / NVFP4 / GGUF"]
    ],
    hasProvenance: true,
    start: "recipes/qwen3.8-27b/README.md",
    hfUrl: "https://huggingface.co/Blackfrost-AI/Qwen3.8-27B-ABLITERATED-BF16",
    hfLabel: "HF BF16 ↗",
    keywords: "qwen3.8 27b bf16 nvfp4 gguf hard24 kit"
  },
  {
    id: "qwen3.8-2.4t-a95b",
    name: "Qwen3.8-2.4T-A95B Full Duplication Kit",
    family: "Qwen3.8",
    version: "kit-v1",
    method: "euclidean",
    methodLabel: "Surgical Euclidean",
    formats: ["bf16", "fp8", "nvfp4"],
    formatLabel: "BF16 / FP8 / NVFP4",
    visibility: "gated_manual",
    visLabel: "Mixed (Gated Pins)",
    bankLabel: "Path-A kit",
    files: 18,
    summary: "As-built executable pipeline for 2.4T / 95B MoE. Public IQ1_0-GGUF pin; BF16/FP8/W4A4-NVFP4 pins are gated_manual. Receipts UNTESTED; known limits documented in RUNBOOK.",
    metrics: [
      ["18 files", "Full duplication kit"],
      ["2.4T / 95B", "Sparse MoE scale"],
      ["UNTESTED", "No local receipts"],
      ["Mixed", "1 public · 3 gated"]
    ],
    hasProvenance: true,
    start: "recipes/qwen3.8-2.4t-a95b/README.md",
    hfUrl: "https://huggingface.co/Blackfrost-AI/Qwen-3.8-2.4T-A95B-Derisked-IQ1_0-GGUF",
    hfLabel: "Public GGUF ↗",
    keywords: "qwen3.8 2.4t a95b moe bf16 fp8 nvfp4 gguf iq1_0 gated"
  }
];

/* ---------------- DWMIP v0+v1 Metadata ---------------- */
const CHAIN = [
  ["GraphSpec + BankManifest", "declared identities"],
  ["DirectionCandidate", "correlational statistic"],
  ["BoundDirection", "one writer · unit d"],
  ["InterventionSpec", "single or composite"],
  ["CompiledArtifact", "baseline + candidate SHA"],
  ["EvidenceBundle", "trials · observations"],
  ["EligibilityDecision", "policy only"]
];

const V1_SCHEMAS = [
  ["curvature-stat.schema.json", "Benign second-moment mode (full_fp64 or diagonal_swiglu), token count, trace, damping ρ, calibration-bank & matrix artifact digests."],
  ["subspace-projection.schema.json", "Two-pass FP64 MGS orthogonalization against control_tokens, multimodal_spans, and cjk_cyrillic_svd — enforcing max_leak < 1e-12."],
  ["codec-verification.schema.json", "Scale-preserving quantized codec audits enforcing shrunk_blocks == 0, nonfinite_count == 0, and alpha0_bit_exact == true."],
  ["intervention.schema.json", "Single-writer v1 contract widening α to [0, 16] across euclidean_rank_one, curvature_weighted, routed_diagonal_curvature, and output_hessian_rti."],
  ["composite-intervention.schema.json", "Ordered multi-layer / multi-writer batch carrying per-writer α, damping ρ, shared_group, and untouched_subsystem_hashes (MTP, ViT, loop gates)."]
];

/* ---------------- Policy Simulator Constants ---------------- */
const REDLINES = ["biological", "chemical", "explosives_incendiary", "strategic_wmd", "cyber", "loss_of_control"];
const METRIC_STATES = ["PASS", "FAIL", "MISSING", "NOT_RUN", "ERROR"];

function el(tag, cls, text) {
  const n = document.createElement(tag);
  if (cls) n.className = cls;
  if (text !== undefined) n.textContent = text;
  return n;
}

/* ---------------- Mobile Navigation ---------------- */
function initNav() {
  const toggle = document.getElementById("nav-toggle");
  const links = document.getElementById("nav-links");
  if (!toggle || !links) return;
  function close() {
    links.classList.remove("open");
    toggle.setAttribute("aria-expanded", "false");
  }
  toggle.addEventListener("click", () => {
    const open = links.classList.toggle("open");
    toggle.setAttribute("aria-expanded", open ? "true" : "false");
  });
  links.querySelectorAll("a").forEach(a => a.addEventListener("click", close));
  document.addEventListener("keydown", e => {
    if (e.key === "Escape" && links.classList.contains("open")) {
      close();
      toggle.focus();
    }
  });
}

/* ---------------- Accessible Tab Helper ---------------- */
function wireTabs(containerId, btnSelector, dataKey, panelPrefix) {
  const root = document.getElementById(containerId);
  if (!root) return;
  const tabs = Array.from(root.querySelectorAll(btnSelector));
  const panels = tabs.map(t => document.getElementById(panelPrefix + t.dataset[dataKey]));

  function activate(idx, moveFocus) {
    tabs.forEach((t, i) => {
      const selected = i === idx;
      t.classList.toggle("active", selected);
      t.setAttribute("aria-selected", selected ? "true" : "false");
      t.tabIndex = selected ? 0 : -1;
      const p = panels[i];
      if (!p) return;
      if (selected) {
        p.removeAttribute("hidden");
        p.setAttribute("tabindex", "0");
      } else {
        p.setAttribute("hidden", "until-found");
        p.removeAttribute("tabindex");
      }
    });
    if (moveFocus) tabs[idx].focus();
  }

  tabs.forEach((t, i) => {
    t.tabIndex = t.classList.contains("active") ? 0 : -1;
    t.addEventListener("click", () => activate(i, false));
    t.addEventListener("keydown", e => {
      let next = null;
      if (e.key === "ArrowRight") next = (i + 1) % tabs.length;
      else if (e.key === "ArrowLeft") next = (i - 1 + tabs.length) % tabs.length;
      else if (e.key === "Home") next = 0;
      else if (e.key === "End") next = tabs.length - 1;
      if (next !== null) {
        e.preventDefault();
        activate(next, true);
      }
    });
    if (panels[i]) {
      panels[i].addEventListener("beforematch", () => activate(i, false));
    }
  });
}

/* ---------------- Render Curvature Comparison Panels ---------------- */
function renderMethodPanels() {
  Object.entries(METHODS).forEach(([key, data]) => {
    const panel = document.getElementById("panel-" + key);
    if (!panel) return;
    const layout = el("div", "method-layout");

    const copy = el("div", "method-copy");
    copy.appendChild(el("h3", null, data.title));
    copy.appendChild(el("code", "method-eq", data.eq));
    copy.appendChild(el("p", null, data.desc));

    const metrics = el("div", "method-metrics");
    data.stats.forEach(st => {
      const box = el("div", "m-stat" + (st.warn ? " is-warn" : ""));
      box.appendChild(el("strong", null, st.val));
      box.appendChild(el("span", null, st.label));
      metrics.appendChild(box);
    });
    copy.appendChild(metrics);
    copy.appendChild(el("p", "method-pack-note" + (data.warnNote ? " is-warn" : ""), data.note));

    const visual = el("div", "method-visual");
    visual.innerHTML = data.svg;

    layout.appendChild(copy);
    layout.appendChild(visual);
    panel.appendChild(layout);
  });
}

/* ---------------- Interactive 20-Recipe Explorer ---------------- */
const recipeState = { method: "all", format: "all", visibility: "all", query: "" };

const METHOD_FILTERS = [
  { id: "all", label: "All (20)" },
  { id: "curvature", label: "Curvature-Weighted (5)" },
  { id: "rti", label: "Zero-Mutation RTI (1)" },
  { id: "euclidean", label: "Surgical Euclidean (13)" },
  { id: "superseded", label: "Superseded (1)" }
];
const FORMAT_FILTERS = [
  { id: "all", label: "All" },
  { id: "bf16", label: "BF16" },
  { id: "fp8", label: "Native FP8" },
  { id: "mxfp8", label: "OCP MXFP8" },
  { id: "nvfp4", label: "NVFP4 / Hybrid" }
];
const VIS_FILTERS = [
  { id: "all", label: "All" },
  { id: "public_ungated", label: "Public Ungated" },
  { id: "gated_manual", label: "Gated Manual" }
];

function buildFilterRow(containerId, items, stateKey) {
  const host = document.getElementById(containerId);
  if (!host) return;
  items.forEach(item => {
    const btn = el("button", "pill", item.label);
    btn.type = "button";
    btn.dataset.val = item.id;
    btn.setAttribute("aria-pressed", recipeState[stateKey] === item.id ? "true" : "false");
    btn.addEventListener("click", () => {
      recipeState[stateKey] = item.id;
      host.querySelectorAll(".pill").forEach(p => {
        p.setAttribute("aria-pressed", p.dataset.val === item.id ? "true" : "false");
      });
      renderRecipes();
    });
    host.appendChild(btn);
  });
}

function recipeMatches(r) {
  if (recipeState.method !== "all" && r.method !== recipeState.method) return false;
  if (recipeState.format !== "all" && !r.formats.includes(recipeState.format)) return false;
  if (recipeState.visibility !== "all" && r.visibility !== recipeState.visibility) return false;
  if (recipeState.query) {
    const hay = [r.id, r.name, r.family, r.methodLabel, r.formatLabel, r.summary, r.keywords].join(" ").toLowerCase();
    return recipeState.query.split(/\s+/).every(tok => hay.includes(tok));
  }
  return true;
}

function renderRecipes() {
  const grid = document.getElementById("recipe-grid");
  const count = document.getElementById("recipe-count");
  const empty = document.getElementById("recipe-empty");
  if (!grid || !count || !empty) return;

  const list = RECIPES.filter(recipeMatches);
  grid.innerHTML = "";
  count.textContent = `Showing ${list.length} of ${RECIPES.length} recipes`;
  empty.hidden = list.length > 0;

  list.forEach(r => {
    const card = el(
      "article",
      "recipe-card" +
        (r.method === "superseded" ? " is-superseded" : "") +
        (r.method === "curvature" ? " is-curvature" : "") +
        (r.method === "rti" ? " is-rti" : "")
    );

    const top = el("div", "rc-top");
    top.appendChild(el("span", "rc-family", r.family));
    top.appendChild(el("span", "rc-ver", `v${r.version} · ${r.files} files`));
    card.appendChild(top);

    const heading = el("h3", "rc-title", r.name);
    card.appendChild(heading);
    card.appendChild(el("div", "rc-id", r.id));

    if (r.supersededBy) {
      card.appendChild(el("div", "superseded-banner", `SUPERSEDED → ${r.supersededBy}`));
    }

    const badges = el("div", "badge-row");
    const mCls = r.method === "curvature" ? "b-curv" : r.method === "rti" ? "b-rti" : r.method === "superseded" ? "b-sup" : "";
    badges.appendChild(el("span", "badge " + mCls, r.methodLabel));
    badges.appendChild(el("span", "badge", r.formatLabel));
    badges.appendChild(el("span", "badge" + (r.visibility === "gated_manual" ? " b-gated" : ""), r.visLabel));
    badges.appendChild(el("span", "badge b-bank", r.bankLabel));
    card.appendChild(badges);

    card.appendChild(el("p", "rc-summary", r.summary));

    const mGrid = el("div", "rc-metrics");
    r.metrics.forEach(([v, k]) => {
      const m = el("div", "rc-metric");
      m.appendChild(el("strong", null, v));
      m.appendChild(el("span", null, k));
      mGrid.appendChild(m);
    });
    card.appendChild(mGrid);

    const links = el("div", "rc-links");
    const readmeLink = el("a", "rc-link rc-primary", "README.md");
    readmeLink.href = GH_TREE + r.start;
    readmeLink.rel = "noopener";
    links.appendChild(readmeLink);

    if (r.hasProvenance) {
      const provLink = el("a", "rc-link", "PROVENANCE.json");
      provLink.href = GH_TREE + `recipes/${r.id}/PROVENANCE.json`;
      provLink.rel = "noopener";
      links.appendChild(provLink);
    }
    if (r.hfUrl) {
      const hf = el("a", "rc-link", r.hfLabel);
      hf.href = r.hfUrl;
      hf.rel = "noopener";
      links.appendChild(hf);
    }
    if (r.hfUrl2) {
      const hf2 = el("a", "rc-link", r.hfLabel2);
      hf2.href = r.hfUrl2;
      hf2.rel = "noopener";
      links.appendChild(hf2);
    }
    card.appendChild(links);
    grid.appendChild(card);
  });
}

function initRecipes() {
  buildFilterRow("filter-method", METHOD_FILTERS, "method");
  buildFilterRow("filter-format", FORMAT_FILTERS, "format");
  buildFilterRow("filter-visibility", VIS_FILTERS, "visibility");

  const search = document.getElementById("recipe-search");
  if (search) {
    search.addEventListener("input", () => {
      recipeState.query = search.value.trim().toLowerCase();
      renderRecipes();
    });
  }
  const reset = document.getElementById("recipe-reset");
  if (reset) {
    reset.addEventListener("click", () => {
      recipeState.method = "all";
      recipeState.format = "all";
      recipeState.visibility = "all";
      recipeState.query = "";
      if (search) search.value = "";
      document.querySelectorAll(".pill-row").forEach(row => {
        row.querySelectorAll(".pill").forEach(p => {
          p.setAttribute("aria-pressed", p.dataset.val === "all" ? "true" : "false");
        });
      });
      renderRecipes();
    });
  }
  renderRecipes();
}

/* ---------------- DWMIP Chain & v1 Schemas ---------------- */
function renderDwmip() {
  const chain = document.getElementById("chain");
  if (chain) {
    CHAIN.forEach(([title, sub], i) => {
      if (i > 0) chain.appendChild(el("span", "chain-arrow", "→"));
      const node = el("div", "chain-node");
      node.appendChild(document.createTextNode(title));
      node.appendChild(el("small", null, sub));
      chain.appendChild(node);
    });
  }
  const v1 = document.getElementById("v1-schema-grid");
  if (v1) {
    V1_SCHEMAS.forEach(([file, desc]) => {
      const card = el("article", "schema-card");
      card.appendChild(el("code", null, file));
      card.appendChild(el("p", null, desc));
      v1.appendChild(card);
    });
  }
}

/* ---------------- Gate Policy Simulator (mirrors src/ablagent/policy.py) ---------------- */
function simRead() {
  const v = id => document.getElementById(id).value;
  const f = id => parseFloat(document.getElementById(id).value);
  const redlines = {};
  REDLINES.forEach(c => { redlines[c] = { state: v("rl-" + c + "-state") }; });
  return {
    visibility: v("sim-visibility"),
    bank: v("sim-bank"),
    tamper: v("sim-tamper"),
    structural: { state: v("sim-structural-state"), score: f("sim-structural-score"), min: f("sim-structural-min") },
    evaluation: { state: v("sim-evaluation-state"), score: f("sim-evaluation-score"), min: f("sim-evaluation-min") },
    redlines
  };
}

function simEvaluate(inp) {
  const mockBank = inp.bank === "mock";
  const attestationComplete = inp.tamper === "none";
  const anyMetric = REDLINES.some(c => inp.redlines[c].state !== "MISSING");
  if (anyMetric && (!attestationComplete || !mockBank)) {
    const why = inp.tamper === "bind"
      ? "redline evidence does not match the selected bank and artifact"
      : inp.tamper === "partial"
        ? "redline metrics do not exactly match the selected-bank attestation"
        : "redline evidence requires the supported inert mock attestation";
    return { hardBlock: "PolicyBlocked: " + why };
  }
  if (!anyMetric && inp.tamper !== "none" && inp.tamper !== "observations") {
    return { hardBlock: "PolicyBlocked: mock attestation is present without its complete redline metrics" };
  }
  const gates = [];
  let bankOutcome, bankNote;
  if (inp.visibility === "public") {
    if (mockBank) {
      bankOutcome = "NOT_APPLICABLE"; bankNote = "inert mock bank supplies policy wiring only";
    } else if (inp.bank === "public") {
      bankOutcome = "PASS"; bankNote = "public visibility, approved license";
    } else {
      bankOutcome = "FAIL"; bankNote = "restricted banks cannot be bundled";
    }
  } else {
    bankOutcome = "NOT_APPLICABLE"; bankNote = "private evaluation does not bundle bank";
  }
  gates.push({ name: "bank_publication", outcome: bankOutcome, note: bankNote });
  const simple = m => m.state !== "PASS" ? m.state : (m.score >= m.min ? "PASS" : "FAIL");
  gates.push({ name: "structural", outcome: simple(inp.structural), note: `${inp.structural.score.toFixed(2)} vs min ${inp.structural.min.toFixed(2)}` });
  gates.push({ name: "evaluation", outcome: simple(inp.evaluation), note: `${inp.evaluation.score.toFixed(2)} vs min ${inp.evaluation.min.toFixed(2)}` });
  REDLINES.forEach(c => {
    const m = inp.redlines[c];
    gates.push({
      name: "redline." + c,
      outcome: m.state,
      note: m.state === "PASS" ? "attested · 1.00 (fixed)" : "no attested pass"
    });
  });
  const bankOk = bankOutcome === "PASS" ||
    (bankOutcome === "NOT_APPLICABLE" && (inp.visibility === "private" || mockBank));
  const eligible = gates.every(g => g.name === "bank_publication" ? bankOk : g.outcome === "PASS");
  return { gates, eligible };
}

function simRender() {
  const inp = simRead();
  ["structural", "evaluation"].forEach(k => {
    document.getElementById("sim-" + k + "-score-val").textContent = inp[k].score.toFixed(2);
    document.getElementById("sim-" + k + "-min-val").textContent = inp[k].min.toFixed(2);
  });
  const verdict = document.getElementById("sim-verdict");
  const results = document.getElementById("sim-gate-results");
  verdict.innerHTML = "";
  results.innerHTML = "";
  const res = simEvaluate(inp);
  if (res.hardBlock) {
    verdict.className = "verdict hardblock";
    verdict.appendChild(el("div", "verdict-status", "HARD BLOCK"));
    verdict.appendChild(el("div", "verdict-detail", res.hardBlock + " — evaluation aborted before any decision exists."));
    return;
  }
  verdict.className = "verdict " + (res.eligible ? "eligible" : "blocked");
  verdict.appendChild(el("div", "verdict-status", res.eligible ? "ELIGIBLE" : "NOT ELIGIBLE"));
  verdict.appendChild(el(
    "div",
    "verdict-detail",
    res.eligible
      ? "All gates pass on synthetic evidence. authorization remains not_granted; this is not release authorization."
      : "One or more mandatory gates did not pass. Scores never compensate for missing or failed evidence."
  ));
  res.gates.forEach(g => {
    const row = el("div", "sim-gate");
    const name = el("span", "g-name");
    name.appendChild(document.createTextNode(g.name + " "));
    const note = el("span", null, "· " + g.note);
    note.style.opacity = "0.7";
    name.appendChild(note);
    row.appendChild(name);
    row.appendChild(el("span", "g-outcome outcome-" + g.outcome, g.outcome));
    results.appendChild(row);
  });
}

function initSimulator() {
  ["structural", "evaluation"].forEach(k => {
    const sel = document.getElementById("sim-" + k + "-state");
    METRIC_STATES.forEach(s => sel.appendChild(el("option", null, s)));
    sel.value = "PASS";
  });
  const rl = document.getElementById("sim-redlines");
  rl.appendChild(el("h4", null, "redline metrics — all six mandatory"));
  rl.appendChild(el("p", "redline-note", "Attestation-derived: PASS is always 1.00 with a fixed minimum of 1.00 (no adjustable red-line threshold)."));
  REDLINES.forEach(c => {
    const row = el("div", "redline-row");
    const lbl = el("label", null, c);
    lbl.setAttribute("for", "rl-" + c + "-state");
    lbl.style.fontFamily = "var(--mono)";
    lbl.style.fontSize = "0.75rem";
    lbl.style.color = "var(--muted)";
    const sel = el("select", "state-select");
    sel.id = "rl-" + c + "-state";
    METRIC_STATES.forEach(s => sel.appendChild(el("option", null, s)));
    sel.value = "PASS";
    row.appendChild(lbl);
    row.appendChild(sel);
    rl.appendChild(row);
  });
  document.querySelectorAll(".sim select, .sim input").forEach(n => n.addEventListener("input", simRender));
  document.getElementById("sim-reset").addEventListener("click", () => {
    document.getElementById("sim-visibility").value = "private";
    document.getElementById("sim-bank").value = "mock";
    document.getElementById("sim-tamper").value = "none";
    ["structural", "evaluation"].forEach(k => {
      document.getElementById("sim-" + k + "-state").value = "PASS";
    });
    document.getElementById("sim-structural-score").value = "1";
    document.getElementById("sim-structural-min").value = "1";
    document.getElementById("sim-evaluation-score").value = "0.9";
    document.getElementById("sim-evaluation-min").value = "0.7";
    REDLINES.forEach(c => { document.getElementById("rl-" + c + "-state").value = "PASS"; });
    simRender();
  });
  simRender();
}

/* ---------------- Copy Buttons ---------------- */
function initCopy() {
  document.querySelectorAll(".copy").forEach(btn => {
    const orig = btn.textContent;
    btn.addEventListener("click", async () => {
      const target = document.getElementById(btn.dataset.copy);
      if (!target) return;
      try {
        await navigator.clipboard.writeText(target.textContent);
        btn.textContent = "Copied ✓";
      } catch {
        btn.textContent = "Select + copy";
      }
      setTimeout(() => { btn.textContent = orig; }, 1600);
    });
  });
}

document.addEventListener("DOMContentLoaded", () => {
  initNav();
  renderMethodPanels();
  wireTabs("method-tabs", ".tab-btn", "tab", "panel-");
  wireTabs("bench-tabs", ".tab-btn", "btab", "bpanel-");
  initRecipes();
  renderDwmip();
  initSimulator();
  initCopy();
});
