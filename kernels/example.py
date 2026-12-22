from ir.validate_subset import validate_triton_subset
from ir.translate import translate_kernel_source
from ir.pp import pretty_kernel
from ir.relational_verifier import verify_annotations

with open("triton_kernels/matmul.py") as f:
    source = f.read()

# Check the supported Triton subset before translation.
violations = validate_triton_subset(source, "matmul_kernel")
assert not violations, violations

# Inspect the typed operations that the verifier will analyze.
kernel = translate_kernel_source(source, "matmul_kernel")
print(pretty_kernel(kernel))

# Prove row equality from the pre and post clauses of the @verif goal.
result = verify_annotations(
    source, "matmul_kernel", {"BLOCK_M": 64, "BLOCK_N": 64, "BLOCK_K": 32}
)
for check in result.checks:
    status = "PROVED" if check.proved else "FAILED"
    print(f"[{status}] {check.name}: {check.details}")
