// Checked consumer of a generated raw kernel contract.
// The reduction is shared by all query group sizes with this head dimension.
use crate::proof::tensor::layout as TL;
use crate::proof::tensor::shape as TS;
use crate::boundary::backend_certificates::support as SUP;
use crate::{boundary::scalar::Scalar, proof::tensor::types::{Tensor2D, Tensor3D}};

verus! {
pub open spec fn merge_side(o: Tensor3D, lse: Tensor2D, groups: int) -> MergeSide {
    let m = o.len() * (groups as nat);
    MergeSide {
        M: m as int,
        partials: Seq::new(m, |i: int| Seq::new(4, |p: int| o[i / groups][4 * (i % groups) + p])),
        logs: Seq::new(m, |i: int| Seq::new(4, |p: int| lse[i / groups][4 * (i % groups) + p])),
        output: TL::tensor2d_allocation(m, __D__, SUP::generated_kernel_allocation_cell()),
    }
}

// The raw theorem compares a launch with one singleton. Apply it twice
// using the same singleton to relate two differently sized launches.
pub proof fn project_merge(o: Tensor3D, lse: Tensor2D, groups: int, i: int, single: MergeSide)
    requires
        groups > 0, 0 <= i < o.len() * groups,
        TS::tensor3d_shape(o, o.len(), (4 * groups) as nat, __D__),
        TS::tensor2d_shape(lse, o.len(), (4 * groups) as nat),
        single.M == 1,
        single.partials == seq![merge_side(o, lse, groups).partials[i]],
        single.logs == seq![merge_side(o, lse, groups).logs[i]],
        TS::tensor2d_shape(single.output, 1, __D__),
    ensures merge_execute(merge_side(o, lse, groups)).output[i] == merge_execute(single).output[0],
{
    let full = merge_side(o, lse, groups);
    let free = MergeBatchInvarianceFree { b: i };
    TL::lemma_tensor2d_allocation_shape(o.len() * (groups as nat), __D__, SUP::generated_kernel_allocation_cell());
    assert forall|r: int, p: int| 0 <= r < full.M && 0 <= p < 4 implies
        (#[trigger] full.partials[r][p]).len() == __D__ by {
        vstd::arithmetic::div_mod::lemma_div_pos_is_pos(r, groups);
        vstd::arithmetic::div_mod::lemma_div_by_multiple_is_strongly_ordered(
            r, o.len() * groups, o.len() as int, groups,
        );
        vstd::arithmetic::div_mod::lemma_div_by_multiple(o.len() as int, groups);
        assert(0 <= r / groups < o.len());
        assert(0 <= 4 * (r % groups) + p < 4 * groups);
    }
    assert(merge_batch_invariance_raw_pre(full, single, free));
    merge_batch_invariance_certificate(full, single, free);
    let a = merge_execute(full);
    let b = merge_execute(single);
    assert forall|c: int| 0 <= c < __D__ implies #[trigger] a.output[i][c] == b.output[0][c] by {
        assert(a.output[free.b + 0][0 + c] == b.output[0][0 + c]);
    }
    assert(merge_execute(full).output[i] =~= merge_execute(single).output[0]);
}
}
