"""Compiler-resolved dependency checks shared by specification tests."""

from pathlib import Path
import re

from scripts.effort.dependencies import load_dependencies

ROOT = Path(__file__).resolve().parents[2]


def rectangular_cases_by_kernel():
    """Group the registered row operators and check disjoint coverage of all cases."""
    from scripts.verification.kernel_qualification_inventory import selected_kernel_cases
    from scripts.verification.verify_attention_interfaces import ATTENTION_WRAPPERS
    from scripts.verification.verify_rectangular_interfaces import OPERATORS

    rows = {}
    for case in selected_kernel_cases():
        contract = case[0]
        identity = (contract["source"], contract["kernel"])
        # The attention merge carries only a batch proof. Its evidence kind
        # alone cannot distinguish it from a standalone rectangular operator.
        rectangular = identity in OPERATORS.values()
        attention = contract["wrapper"] in ATTENTION_WRAPPERS
        mutation = contract["evidence"] == "exact_effect_certificate"
        assert sum((rectangular, attention, mutation)) == 1, identity
        if rectangular:
            rows.setdefault(contract["kernel"], []).append(case)
    assert set(rows) == {kernel for _, kernel in OPERATORS.values()}
    return rows


def page_constants_source():
    """Copy the actual compiled/spec page constants into small Verus harnesses."""
    source = (ROOT / "src/types.rs").read_text()
    items = re.findall(
        r"^(?:#\[verifier::inline\]\n)?pub (?:spec )?const BLOCK_SIZE(?:_SPEC)?:[^;]+;",
        source, re.M,
    )
    assert len(items) == 2
    return "\n".join(items)


def compiler_closure(root):
    inventory = load_dependencies(ROOT)
    declarations = inventory["declarations"]
    pending = ["vosti_verus::" + root]
    seen = set()
    while pending:
        name = pending.pop()
        if name in seen:
            continue
        seen.add(name)
        declaration = declarations[name]
        pending.extend(declaration["references"])
    return {name: declarations[name] for name in seen}


def attention_adapter_header():
    return f'''
use vstd::prelude::*;
#[path = "{ROOT / 'src/boundary/scalar.rs'}"] pub mod scalar_boundary;
mod fixture_types {{
    use vstd::prelude::*;
    verus! {{
        pub struct FloatParameterBits {{ pub bits: u64 }}
        pub struct AttentionGeometryRepr {{
            pub num_attention_heads: nat,
            pub num_key_value_heads: nat,
            pub head_dim: nat,
        }}
    }}
    pub type Scalar = super::scalar_boundary::Scalar;
    pub type BlockId = u64;
    pub type Tensor1D = Seq<Scalar>;
    pub type Tensor2D = Seq<Tensor1D>;
    pub type Tensor3D = Seq<Tensor2D>;
    pub type Tensor4D = Seq<Tensor3D>;
    pub type KVCacheLayerRepr = Tensor3D;
    pub type IntTensor2D = Seq<Seq<int>>;
}}
#[path = "{ROOT / 'src/proof/tensor/geometry.rs'}"] pub mod common;
#[path = "{ROOT / 'src/proof/tensor/seq_flatten.rs'}"] pub mod seq_flatten;
mod proof {{
pub mod model {{ pub mod types {{ pub use crate::fixture_types::*; }} }}
pub mod tensor {{
pub mod types {{ pub use crate::fixture_types::*; }}
pub use crate::common as geometry;
pub use crate::seq_flatten as seq_flatten;

    #[path = "{ROOT / 'src/proof/tensor/attention_projection.rs'}"] pub mod attention_projection;
    #[path = "{ROOT / 'src/proof/tensor/paged.rs'}"] pub mod paged;
    #[path = "{ROOT / 'src/proof/tensor/shape.rs'}"] pub mod shape;
    #[path = "{ROOT / 'src/proof/tensor/layout.rs'}"] pub mod layout;

}}
}}
mod boundary {{
pub use crate::scalar_boundary as scalar;
 pub mod backend_certificates {{
    #[path = "{ROOT / 'src/boundary/backend_certificates/support.rs'}"] pub mod support;
}} }}

mod model_config {{ pub use crate::fixture_types::*; }}
mod types {{
    pub use crate::fixture_types::*;
    use vstd::prelude::*;
    verus! {{ {page_constants_source()} }}
}}

fn main() {{}}
'''


def attention_relocation_caller(head_dim, heads=1, kv_heads=1):
    caller = (ROOT / "python/tests/fixtures/raw_attention_relocation_caller.rs").read_text()
    return (caller.replace("__Q_WIDTH__", str(head_dim * heads))
            .replace("__KV_WIDTH__", str(head_dim * kv_heads))
            .replace("__H__", str(heads)).replace("__HKV__", str(kv_heads)))
