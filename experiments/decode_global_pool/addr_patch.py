"""Patch only the A5 MX-A8W4 vector prologue; leave installed CANN files untouched."""

import difflib
import hashlib
import pathlib
import sys

src = pathlib.Path(sys.argv[1])
original = s = src.read_text()
print("Blaze source", hashlib.sha256(original.encode()).hexdigest())


def edit(old, new):
    global s
    assert s.count(old) == 1, old
    s = s.replace(old, new)


edit(
    "struct GmParams {\n        ProblemShape problemShape;",
    "struct GmParams {\n        GM_ADDR slotMap;\n        ProblemShape problemShape;",
)
edit(
    "                    __gm__ typename BlockPrologue::InType* groupWeightGm = weightGm_;",
    """                    // Only weight and ScaleB use the physical index; M and output stay logical.
                    groupIdx = static_cast<uint32_t>(reinterpret_cast<__gm__ int32_t*>(params.slotMap)[loopIdx]);
                    __gm__ typename BlockPrologue::InType* groupWeightGm = weightGm_;""",
)
edit(
    "groupWeightGm += static_cast<uint64_t>(groupIdx) * ((nSize * kSize) >> 1U);",
    "groupWeightGm = reinterpret_cast<__gm__ typename BlockPrologue::InType*>("
    "reinterpret_cast<__gm__ uint64_t*>(weightGm_)[groupIdx]);",
)
edit(
    "groupScaleBGm += static_cast<uint64_t>(groupIdx) * nSize * scaleKSize;",
    "groupScaleBGm = reinterpret_cast<__gm__ typename BlockMmad::ScaleBType*>("
    "reinterpret_cast<__gm__ uint64_t*>(antiquantScaleGm_)[groupIdx]);",
)
pathlib.Path("pointers.h").write_text(s)
pathlib.Path("pointer.diff").write_text(
    "".join(
        difflib.unified_diff(
            original.splitlines(True),
            s.splitlines(True),
            "a/kernel_wqgmm_mix_weight_prologue.h",
            "b/kernel_wqgmm_mix_weight_prologue.h",
        )
    )
)
