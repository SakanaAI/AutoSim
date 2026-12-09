/** The data-plane decode precision, mirrored from `py/autosim_eval/decode.py`.
 *
 * The Python data plane decodes stored fields into float32 arrays and transports them at the same
 * width across the parent/child eval boundary. This constant is the control plane's copy of that
 * fact, used only for PROVENANCE — the value that lands in `run.json` so a recording says which
 * decode era it was produced in. It is deliberately a plain string and not read back by any code
 * path: the data plane is the authority on its own dtype.
 *
 * 🔴 HARD ERA BOUNDARY. Recordings from pins before the float32 era decoded at float64 and are NOT
 * digit-exact reproducible against float32-era recordings; comparisons across it are label-only.
 * ABSENCE of a `dataDecode` block in `run.json` (or of `kb_meta.decodeDtype` in a KB) means the
 * float64 era. See README "Data decode precision".
 *
 * Keep this in sync with `DECODE_DTYPE_NAME` in `py/autosim_eval/decode.py`; a test pins them equal.
 */
export const TRANSPORT_DTYPE = "float32";
