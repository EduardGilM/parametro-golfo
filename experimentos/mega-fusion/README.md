# Mega-Fusion (`experimentos/mega-fusion`)

Arquitectura unificada y modular para competir por el **#1 estricto (≤500.000 filas, ≤3,0×10¹⁷ FLOPs)** en Parámetro Minigolfo, construida desde cero sobre el tronco SOTA actual (`alberti-v4` PR #193 + `moe128g` PR #211/#251 + Full SOAP 2D PR #248 + Memoria exacta de n-gramas PR #246) integrando con rigor empírico:

- **MoME-Ultra v2 (PR #227):** memorias enrutadas `1_2_12` + `Bigram-MoME CRT 1_2_8` + `MoME-KV`, sustituyendo los `value_emb_tables` estáticos (4,19M activos en `6ND`) para liberar **~3,8M parámetros activos (~17,7 PF)** y añadir ~198M parámetros de memoria dispersa con dropout acoplado por época y `wd_mome=0.02`.
- **Stable LatentMoE++ (PR #236):** dos niveles integrados:
  - Universales en todos los presets Mega-Fusion: máscara anti-ghost (`σ(z) ≥ 1e-6`), `router_no_slow_mom=True` estricto y **D1 Latent-Key AttnRes** sobre los U-Net skips.
  - Modo completo `moe_mode="latent_pp"` (`megafusion_v1_latentpp`): **subespacios duales `S=2`** (`r=176`, rango de escritura `352 = 68,75%` de `d=512`), 256 expertos `top-12` (`m=192`), **Double RMSNorm + Bounded Radial Gain** y **Global Exact Language-Weighted Quantile Balancing** (`λ=0.5`).
- **KAN v4 (PR #140 / #89):** `Spline-KAN7` en FFNs compartida y enrutada + **Cross-SplineKAN** aislada por `<eos>` únicamente en la FFN compartida (nunca en filas ordenadas de `grouped_mm`) + `kan_read` inicializado a cero solo para la cabeza generadora + spline `delta3` sobre conteos de sufijos.
- **Memory Mosaics (PR #237):** desplazamiento `K_{s-1}` con reset exacto por `<eos>` en la última cabeza KV en capas medias `(3, 6, 9, 12, 15)` (`+5` parámetros, `0` FLOPs de matmul).
- **Tapered MoE (PR #233):** ablación **exactamente iso-FLOP / iso-parámetros / iso-NS5** sobre el reparto de expertos por capa (`[96]*6+[128]*6+[160]*6` inverso vs `[128]*18` uniforme vs `[160]*6+[128]*6+[96]*6` directo) + sonda diagnóstica de novedad por profundidad (`novelty_probe.py`, TLM §4).
- **DPCNet Lite (PR #88/#100):** mixer híbrido **DeltaProduct-R2 WY por bloques (`C=16`) + AxisWrite Hillis-Steele (`C=32`)**, 100% aislado por `<eos>` (`0.0` fuga entre documentos), compilable y detrás de `--preset megafusion_v1_dpc` / `megafusion_v1_all` (desactivado en el flagship por coste activo).
- **Morfología & Iberia-MoE (PR #125/#206):** `MorphEmbed + MoS-Morph` NFKC/casefold nativo (MoRE descartado tras perder `+8,05 mBPB` en el piloto `B120-tied-nomask` por compartir pesos entre expertos) + `--rep-assign-mask-p` opcional solo en filas repetidas (`>500k`).
- **Etapa 2 Memoria exacta de n-gramas (PR #246):** soporte nativo (`ngram_cmax=7`) en `modeling_megafusion.py` y constructor/ajustador completo en `ngram_memory.py` (`0,35 PF` ya reservados en la auditoría de todos los presets).

## Tabla auditada de presets (`11.953` pasos, `B=64`, `micro=32`, `T=1000`, `SOAP 2D + NS-5 + reserva Etapa 2 = 0,35 PF`)

| Preset | Params totales | Params activos | `6ND` (PF) | Extendido causal (PF) | Total + Etapa 2 (PF) | Margen | Uso recomendado |
|---|---:|---:|---:|---:|---:|---:|---|
| `sota_control` | 714,22M | 65,16M | 299,10 | 288,39 | **299,45** | +0,18% | Control exacto PR #211 + #248 SOAP 2D + #251 NS-5 + #246 |
| `megafusion_v1_ve_lite` | 714,30M | 65,24M | 299,47 | 288,93 | **299,82** | +0,06% | **Candidato #1 conservador** (VE estático + Mosaic + KAN v4 + AttnRes-16 + anti-ghost) |
| `megafusion_v1` | 908,77M | 61,55M | 282,49 | 291,15 | **291,50** | +2,83% | **Flagship #1 principal** (MoME `1_2_12` + CRT `1_2_8` + MoME-KV + KAN v4 + Mosaic + AttnRes-64) |
| `megafusion_v1_latentpp` | 846,85M | 62,59M | 287,29 | 298,48 | **298,83** | +0,39% | **Gemelo Dual-Subspace LatentMoE++** (`S=2, r=176`, rango 352, 256e top-12, Radial Gain, QB) |
| `megafusion_v1_taper_inv` | 908,77M | 61,55M | 282,49 | 291,15 | **291,50** | +2,83% | Ablación iso-FLOP Taper inverso `[96]*6+[128]*6+[160]*6` |
| `megafusion_v1_taper_dir` | 908,77M | 61,55M | 282,49 | 291,15 | **291,50** | +2,83% | Control espejo Taper directo `[160]*6+[128]*6+[96]*6` |
| `megafusion_v1_dpc` | 896,62M | 63,03M | 289,30 | 296,31 | **296,66** | +1,11% | Ablación híbrida `DPCNetLite` WY (capas 4, 13) |
| `megafusion_v1_all` | 806,10M | 62,45M | 286,65 | 292,41 | **292,76** | +2,41% | Unificación completa (LatentMoE++ `r=160` + Taper inv + MoME + KAN v4 + Mosaic + DPC 4,13) |

> **Nota sobre presupuesto extra en `megafusion_v1`:** al sobrar `8,50 PF` (+2,83%) a `11.953` pasos, el entrenador admite `--auto-fill-budget` para rellenar automáticamente hasta `299,6 PF` (~`12.290` pasos) o mantener `11.953` pasos exactos para comparar 1:1 en tokens con `sota_control`. Todos los presets mantienen buffers persistentes en `<0,085%` (debajo del umbral `0,1%` de `verificar.py`).

## Plan recomendado de ejecución en GPU

1. **Pilotos rápidos (~150k filas = ~2.343 pasos, ~10-15 min en B200/H200):**
   - `sota_control` vs `megafusion_v1_ve_lite` vs `megafusion_v1` vs `megafusion_v1_latentpp`
   - Ejecutar `novelty_probe.py` sobre `ck_100` del piloto para decidir empíricamente si `taper_inv`, `uniform` o `taper_dir` merece ir al run completo (y opcionalmente probar `megafusion_v1_dpc`).
2. **Runs completos de 3×10¹⁷ FLOPs (5 cortes `ck_010..ck_100` + Etapa 2 n-gramas + `lm_eval` oficial):**
   - Lanzar los 2 mejores candidatos (recomendado: **`megafusion_v1`** + **`megafusion_v1_ve_lite`** o **`megafusion_v1_latentpp`**).

## Comandos listos para ejecutar

### Verificación local (CPU, ~14s)
```bash
python experimentos/mega-fusion/test_megafusion.py
python experimentos/mega-fusion/flops_audit_megafusion.py --preset all --device meta
```

### Entrenamiento local en GPU (B200 / H200 / H100)
```bash
# Piloto rápido 150k filas
python experimentos/mega-fusion/train_megafusion.py \
  --preset megafusion_v1 --max-rows 150000 --cuts 100 \
  --out resultados/pilot150k_megafusion_v1_s101

# Run completo 3e17 FLOPs (11.953 pasos, 5 cortes, SOAP 2D + NS-5)
python experimentos/mega-fusion/train_megafusion.py \
  --preset megafusion_v1 --max-rows 765000 --wrap-rows 500000 \
  --batch 64 --micro 32 --opt-2d soap --expert-ns-iters 5 \
  --cuts 10,25,50,75,100 --save-raw-ck100 \
  --out resultados/full_megafusion_v1_s101

# Etapa 2: Memoria exacta de n-gramas (PR #246) sobre ck_100
python experimentos/mega-fusion/ngram_memory.py \
  --ck resultados/full_megafusion_v1_s101/ck_100 \
  --tokens-mm resultados/cache/shard_0_tokens.uint16 \
  --table-rows 499200 --fit-start 499200 --fit-count 800 \
  --table-dir resultados/cache/ngram_tables/R499200 \
  --out resultados/full_megafusion_v1_s101/ck_100_ng

# Sonda de novedad por profundidad (TLM §4) para validar dirección de Tapered MoE
python experimentos/mega-fusion/novelty_probe.py \
  --ck resultados/pilot150k_megafusion_v1_s101/ck_100 \
  --tokens-mm resultados/cache/shard_0_tokens.uint16

# Evaluación oficial held-out v1.2 (40/20/20/20 ES/CA/GL/EU)
python -m lm_eval --model hf \
  --model_args pretrained=resultados/full_megafusion_v1_s101/ck_100_ng,prefix_token_id=1,trust_remote_code=True,dtype=float32 \
  --tasks spanislm_bpb_heldout --include_path evals/bpb_heldout/tasks \
  --batch_size 16 --output_path resultados/full_megafusion_v1_s101/eval_bpb/ck_100_ng
```

### Ejecución en Modal (B200/H200 con Etapa 1 + Etapa 2 + `lm_eval` automático)
```bash
modal run experimentos/mega-fusion/modal_app.py::prepare_data
modal run --detach experimentos/mega-fusion/modal_app.py::run_full --preset megafusion_v1
modal run --detach experimentos/mega-fusion/modal_app.py::run_full --preset megafusion_v1_ve_lite
modal run --detach experimentos/mega-fusion/modal_app.py::run_full --preset megafusion_v1_latentpp
```

## Estructura de archivos

- `modeling_megafusion.py` — Modelo HF autocontenido (`MegaFusionConfig`, `MegaFusionForCausalLM`) y 8 presets auditados.
- `optim_megafusion.py` — `MegaFusionOptimizer`: SOAP 2D + NorMuon 3D NS-5 + AdEMAMix seguro solo denso + MoME AdamW.
- `flops_audit_megafusion.py` — Auditoría dual honesta (`FlopCounterMode` MATH + `6ND` + reserva Etapa 2).
- `train_megafusion.py` — Entrenador estricto ≤500k filas con gate de FLOPs antes del paso 1 y reanudación determinista.
- `ngram_memory.py` — Constructor de tablas exactas 3..7-gram y ajuste de compuerta de estado (PR #246).
- `novelty_probe.py` — Diagnóstico de novedad por capa (TLM §4) para Tapered MoE.
- `modal_app.py` — Runner completo en Modal B200/H200.
- `test_megafusion.py` — Suite de 8 pruebas unitarias (causalidad PR #149, aislamiento `<eos>`, paridad exacta PR #248, reanudación de optimizador, recarga HF + Etapa 2, igualdad exacta `meta` vs CPU `FlopCounterMode`, equivalencia exacta WY chunked).
- `NOTICE` — Atribuciones completas de todas las PRs y artículos integrados.
