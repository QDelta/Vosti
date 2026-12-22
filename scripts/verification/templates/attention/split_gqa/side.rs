    // Each packed row holds one lane of every KV group.
    let heads = TL::split_last_axis(q, h, __D__);
    SplitSide {
        q: Seq::new(__PACK__ * q.len(), |r: int|
            Seq::new(hkv, |g: int| heads[r / __PACK__][__PACK__ * g + r % __PACK__])),
        k_cache: TL::split_last_axis_3d(k, hkv, __D__),
        v_cache: TL::split_last_axis_3d(v, hkv, __D__),
        block_table: PL::rectangular_page_table(table, PL::page_table_width(table)),
        cu_seqlens_q: Seq::new(cu_q.len(), |i: int| __PACK__ * cu_q[i]),
        cu_seqlens_k: cu_k,
        o: TL::tensor3d_allocation(__PACK__ * q.len(), 4 * hkv, __D__, fill),
        lse: TL::tensor2d_allocation(__PACK__ * q.len(), 4 * hkv, fill),
        scale_log2: scale, max_seqlen_q: __PACK__ * max_q as int,
        B: table.len() as int, H: hkv as int, HS: 4 * hkv as int, Hkv: hkv as int,
        MAX_NUM_PAGES: PL::page_table_width(table) as int,
        NUM_PAGES: k.len() as int, Tk: cu_k[table.len() as int], Tq: __PACK__ * q.len() as int,
    }
