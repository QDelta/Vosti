// One merge program per (packed row, KV head). A single merge interface
// serves all pack sizes with this vector width.
use super::merge_d__D__::*;

verus! {
pub open spec fn merge_index(t: int, h: int, groups: int) -> int {
    (__PACK__ * t + h % __PACK__) * groups + h / __PACK__
}

pub proof fn checked_merge_index(t: int, h: int, groups: int, rows: int)
    requires groups > 0, 0 <= h < __PACK__ * groups, 0 <= t < rows / __PACK__,
    ensures ({
        let i = merge_index(t, h, groups);
        &&& 0 <= i < rows * groups
        &&& i / groups == __PACK__ * t + h % __PACK__
        &&& i % groups == h / __PACK__
    }),
{
    let r = __PACK__ * t + h % __PACK__;
    let g = h / __PACK__;
    assert(0 <= r < rows && 0 <= g < groups);
    vstd::arithmetic::div_mod::lemma_fundamental_div_mod_converse(r * groups + g, groups, r, g);
    assert(0 <= r * groups + g < rows * groups) by (nonlinear_arith)
        requires 0 <= r < rows, 0 <= g < groups;
}

pub struct GqaResult {
    pub o: Seq<Seq<Seq<Scalar>>>,
}

pub open spec fn gqa_execute(side: SplitSide) -> GqaResult {
    let s = split_execute(side);
    let merged = merge_execute(merge_side(s.o, s.lse, s.H));
    GqaResult {
        o: Seq::new(side.o.len() / __PACK__, |t: int| Seq::new((__PACK__ * side.H) as nat, |h: int|
            Seq::new(__D__, |c: int| merged.output[merge_index(t, h, side.H)][c]))),
    }
}

pub open spec fn scratch_valid(s: SplitSide) -> bool {
    &&& s.H > 0 && s.HS == 4 * s.H
    &&& TS::tensor3d_shape(s.o, s.o.len(), s.HS as nat, __D__)
    &&& TS::tensor2d_shape(s.lse, s.o.len(), s.HS as nat)
}

pub open spec fn same_partials(a: SplitSide, b: SplitSide, i: int, j: int) -> bool {
    &&& forall|hs: int| 0 <= hs < a.HS ==> #[trigger] a.lse[i][hs] == b.lse[j][hs]
    &&& forall|hs: int, c: int| 0 <= hs < a.HS && 0 <= c < __D__ ==>
        #[trigger] a.o[i][hs][c] == b.o[j][hs][c]
}

pub proof fn project_head(left: SplitSide, right: SplitSide, t: int, u: int, h: int)
    requires
        scratch_valid(split_execute(left)), scratch_valid(split_execute(right)),
        left.H == right.H, 0 <= h < __PACK__ * left.H,
        0 <= t < left.o.len() / __PACK__, 0 <= u < right.o.len() / __PACK__,
        same_partials(split_execute(left), split_execute(right),
            __PACK__ * t + h % __PACK__, __PACK__ * u + h % __PACK__),
    ensures gqa_execute(left).o[t][h] == gqa_execute(right).o[u][h],
{
    let a = split_execute(left);
    let b = split_execute(right);
    let x = merge_side(a.o, a.lse, a.H);
    let y = merge_side(b.o, b.lse, b.H);
    let i = merge_index(t, h, a.H);
    let j = merge_index(u, h, b.H);
    checked_merge_index(t, h, a.H, a.o.len() as int);
    checked_merge_index(u, h, b.H, b.o.len() as int);
    assert forall|p: int| 0 <= p < 4 implies
        #[trigger] x.partials[i][p] == y.partials[j][p] by {
        assert(0 <= 4 * (i % a.H) + p < a.HS);
        assert(x.partials[i][p] =~= y.partials[j][p]);
    }
    assert(x.partials[i] =~= y.partials[j]);
    assert(x.logs[i] =~= y.logs[j]);
    let single = MergeSide {
        M: 1, partials: seq![x.partials[i]], logs: seq![x.logs[i]],
        output: TL::tensor2d_allocation(1, __D__, SUP::generated_kernel_allocation_cell()),
    };
    TL::lemma_tensor2d_allocation_shape(1, __D__, SUP::generated_kernel_allocation_cell());
    project_merge(a.o, a.lse, a.H, i, single);
    project_merge(b.o, b.lse, b.H, j, single);
    assert(gqa_execute(left).o[t][h] =~= gqa_execute(right).o[u][h]);
}

pub open spec fn packed_selector(
    free: SplitSelectedRowPrefixEquivalenceFree, lane: int,
) -> SplitSelectedRowPrefixEquivalenceFree {
    SplitSelectedRowPrefixEquivalenceFree {
        selected_left_row: __PACK__ * free.selected_left_row + lane,
        selected_right_row: __PACK__ * free.selected_right_row + lane,
    }
}

// A consistent permutation could preserve row invariance. Independently
// check the query head, flat scratch address, and unpacked output index.
pub proof fn checked_head_layout(
    q: Tensor2D, k: KVCacheLayerRepr, v: KVCacheLayerRepr,
    table: Seq<Seq<BlockId>>, cu_q: Seq<int>, cu_k: Seq<int>, max_q: nat,
    scale: Scalar, window: nat, fill: Scalar, groups: nat, t: int, h: int, p: int, c: int,
)
    requires
        groups > 0, TS::tensor2d_shape(q, q.len(), __PACK__ * groups * __D__),
        cu_k.len() == table.len() + 1,
        0 <= t < q.len(), 0 <= h < __PACK__ * groups, 0 <= p < 4, 0 <= c < __D__,
    ensures ({
        let side = adapter_side(q, k, v, table, cu_q, cu_k, max_q,
            __PACK__ * groups, groups, scale, window, fill);
        let s = split_execute(side);
        let m = merge_side(s.o, s.lse, s.H);
        let r = t * __PACK__ + h % __PACK__;
        let g = h / __PACK__;
        let i = t * (__PACK__ * groups) + (h % __PACK__) * groups + g;
        &&& 0 <= r < side.Tq && 0 <= g < side.H && side.H == groups && side.Hkv == groups
        &&& side.q[r][g][c] == q[t][__D__ * h + c]
        &&& m.M == (__PACK__ * groups) * q.len() && 0 <= i < m.M
        &&& merge_index(t, h, groups as int) == i
        &&& 4 * i + p == (4 * groups) * r + 4 * g + p
        &&& m.partials[i][p][c] == s.o[r][4 * g + p][c]
        &&& m.logs[i][p] == s.lse[r][4 * g + p]
        &&& gqa_execute(side).o[t][h][c] == merge_execute(m).output[i][c]
    }),
{
    TL::lemma_split_last_axis_shape(q, q.len(), __PACK__ * groups, __D__);
    let r = t * __PACK__ + h % __PACK__;
    let g = h / __PACK__;
    let i = t * (__PACK__ * groups) + (h % __PACK__) * groups + g;
    assert(r / __PACK__ == t && __PACK__ * g + r % __PACK__ == h);
    checked_merge_index(t, h, groups as int, (__PACK__ * q.len()) as int);
    assert(i == r * groups + g) by (nonlinear_arith)
        requires i == t * (__PACK__ * groups) + (h % __PACK__) * groups + g,
            r == t * __PACK__ + h % __PACK__;
    assert((__PACK__ * q.len()) * groups == (__PACK__ * groups) * q.len()) by (nonlinear_arith);
    assert(4 * i + p == (4 * groups) * r + 4 * g + p) by (nonlinear_arith)
        requires i == r * groups + g;
}
}
