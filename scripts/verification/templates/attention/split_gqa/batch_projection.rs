    let free = SplitBatchInvarianceFree { x: i };
    TL::lemma_tensor3d_allocation_shape(__PACK__ * q.len(), 4 * hkv, __D__, fill);
    TL::lemma_tensor3d_allocation_shape(__PACK__ * qlen, 4 * hkv, __D__, fill);
    TL::lemma_tensor2d_allocation_shape(__PACK__ * q.len(), 4 * hkv, fill);
    TL::lemma_tensor2d_allocation_shape(__PACK__ * qlen, 4 * hkv, fill);
    assert forall|r: int| 0 <= r < __PACK__ * qlen implies
        #[trigger] left.q[__PACK__ * start + r] == right.q[r] by {
        assert((__PACK__ * start + r) / __PACK__ == start + r / __PACK__);
        assert((__PACK__ * start + r) % __PACK__ == r % __PACK__);
        assert(left.q[__PACK__ * start + r] =~= right.q[r]);
    }
    assert(split_batch_invariance_raw_pre(left, right, free));
    split_batch_invariance_certificate(left, right, free);
    let sa = split_execute(left);
    let sb = split_execute(right);
    assert(scratch_valid(sa) && scratch_valid(sb));
    let a = gqa_execute(left);
    let b = gqa_execute(right);
    assert(TS::tensor3d_shape(a.o, q.len(), h, __D__));
    assert(TS::tensor3d_shape(b.o, qlen, h, __D__));
    assert forall|r: int, g: int| 0 <= r < qlen && 0 <= g < h implies
        #[trigger] a.o[start + r][g] == b.o[r][g] by {
        let p = __PACK__ * r + g % __PACK__;
        assert(0 <= p < __PACK__ * qlen);
        assert forall|hs: int| 0 <= hs < 4 * hkv implies
            #[trigger] sa.lse[__PACK__ * start + p][hs] == sb.lse[p][hs] by {
            assert(sa.lse[sa.cu_seqlens_q[i] + p][0 + hs] == sb.lse[sb.cu_seqlens_q[0] + p][0 + hs]);
        }
        assert forall|hs: int, c: int| 0 <= hs < 4 * hkv && 0 <= c < __D__ implies
            #[trigger] sa.o[__PACK__ * start + p][hs][c] == sb.o[p][hs][c] by {
            assert(sa.o[sa.cu_seqlens_q[i] + p][0 + hs][0 + c] == sb.o[sb.cu_seqlens_q[0] + p][0 + hs][0 + c]);
        }
        assert(same_partials(sa, sb, __PACK__ * start + p, p));
        project_head(left, right, start + r, r, g);
    }
    TL::lemma_merge_last_axis_region_equality(a.o, b.o, start, 0, qlen, h, __D__);
    assert(TL::merge_last_axis(b.o).subrange(0, qlen as int) =~= TL::merge_last_axis(b.o));
