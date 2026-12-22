    TL::lemma_tensor3d_allocation_shape(__PACK__ * qa.len(), 4 * hkv, __D__, fill);
    TL::lemma_tensor3d_allocation_shape(__PACK__ * qb.len(), 4 * hkv, __D__, fill);
    TL::lemma_tensor2d_allocation_shape(__PACK__ * qa.len(), 4 * hkv, fill);
    TL::lemma_tensor2d_allocation_shape(__PACK__ * qb.len(), 4 * hkv, fill);
    let sa = split_execute(left);
    let sb = split_execute(right);
    assert(scratch_valid(sa) && scratch_valid(sb));
    let a = gqa_execute(left);
    let b = gqa_execute(right);
    assert(TS::tensor3d_shape(a.o, qa.len(), h, __D__));
    assert(TS::tensor3d_shape(b.o, qb.len(), h, __D__));
    assert forall|g: int| 0 <= g < h implies #[trigger] a.o[ja][g] == b.o[jb][g] by {
        let lane = g % __PACK__;
        let free = packed_selector(SplitSelectedRowPrefixEquivalenceFree {
            selected_left_row: ja, selected_right_row: jb,
        }, lane);
        let i = __PACK__ * ja + lane;
        let j = __PACK__ * jb + lane;
        assert(i / __PACK__ == ja && j / __PACK__ == jb && i % __PACK__ == j % __PACK__);
        assert(left.q[i] =~= right.q[j]);
        assert(split_selected_row_prefix_equivalence_raw_pre(left, right, free));
        split_selected_row_prefix_equivalence_certificate(left, right, free);
        assert forall|hs: int| 0 <= hs < 4 * hkv implies
            #[trigger] sa.lse[i][hs] == sb.lse[j][hs] by {
            assert(sa.lse[free.selected_left_row + 0][0 + hs] == sb.lse[free.selected_right_row + 0][0 + hs]);
        }
        assert forall|hs: int, c: int| 0 <= hs < 4 * hkv && 0 <= c < __D__ implies
            #[trigger] sa.o[i][hs][c] == sb.o[j][hs][c] by {
            assert(sa.o[free.selected_left_row + 0][0 + hs][0 + c] == sb.o[free.selected_right_row + 0][0 + hs][0 + c]);
        }
        assert(same_partials(sa, sb, i, j));
        project_head(left, right, ja, jb, g);
    }
    TL::lemma_merge_last_axis_region_equality(a.o, b.o, ja, jb, 1, h, __D__);
    assert(TL::merge_last_axis(a.o).subrange(ja, ja + 1)[0]
        == TL::merge_last_axis(b.o).subrange(jb, jb + 1)[0]);
