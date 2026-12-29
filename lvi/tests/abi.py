"""Check the C++ symbols used by RTLD_NEXT and exclude a second graph writer."""
import subprocess
import sys
from pathlib import Path


def exports(path):
    output = subprocess.check_output(["nm", "-D", "--defined-only", path], text=True)
    return {line.split()[-1] for line in output.splitlines() if line.strip()}


build = Path(sys.argv[1])
host = exports(build/"liblvi_async_owner.so")
orb = exports(build/"libORB_SLAM3.so")
for exporter, symbols in {
    "keyframe_bow": {"_ZN9ORB_SLAM38KeyFrame10ComputeBoWEv"},
    "mp_commit": {"_ZN5joint12pointRetiredEmPN9ORB_SLAM38MapPointE",
                  "_ZN9ORB_SLAM311LviBaExport8completeEmmlPKc"},
}.items():
    hooks = exports(build/(exporter+".so"))
    missing = symbols - (hooks & host)
    if missing:
        raise RuntimeError(f"Incompatible {exporter} callbacks: {missing}")
# The initialization adapter forwards to this exact constructor in ORB.
constructor = "_ZN9ORB_SLAM314LviGuidedDepth10CompletionC1ERKN2cv3MatES5_lPKcNS0_6ConfigE"
if constructor not in (orb & exports(build/"initial_span_hook.so")):
    raise RuntimeError("Incompatible guided-depth initialization hook")
for symbol in orb | host:
    if "LoopClosing" in symbol and any(name in symbol for name in (
            "NewDetectCommonRegions", "CorrectLoop", "MergeLocal", "RunGlobalBundleAdjustment")):
        raise RuntimeError(f"Unexpected ORB loop writer: {symbol}")
print("PASS guided depth, native BoW and MP callbacks, no ORB loop correction")
