    let free = __FREE__ { __PORT_BATCH_SELECTOR__: i };
    assert(__PRE__(left, right, free));
    __CERT__(left, right, free);
    let a = __EXEC__(left);
    let b = __EXEC__(right);
    assert(__POST__(a, b, free));
    assert(TS::tensor3d_shape(a.__PORT_OUTPUT__, q.len(), h, __D__));
    assert(TS::tensor3d_shape(b.__PORT_OUTPUT__, qlen, h, __D__));
    assert forall|r: int, g: int, c: int|
        0 <= r < qlen && 0 <= g < h && 0 <= c < __D__ implies
            (#[trigger] a.__PORT_OUTPUT__[start + r][g][c]) == b.__PORT_OUTPUT__[r][g][c] by {
        assert(a.__PORT_OUTPUT__[a.__PORT_QUERY_OFFSETS__[i] + r][0 + g][0 + c]
            == b.__PORT_OUTPUT__[b.__PORT_QUERY_OFFSETS__[0] + r][0 + g][0 + c]);
    }
    TL::lemma_merge_last_axis_region_equality(a.__PORT_OUTPUT__, b.__PORT_OUTPUT__, start, 0, qlen, h, __D__);
    assert(TL::merge_last_axis(b.__PORT_OUTPUT__).subrange(0, qlen as int) =~= TL::merge_last_axis(b.__PORT_OUTPUT__));
