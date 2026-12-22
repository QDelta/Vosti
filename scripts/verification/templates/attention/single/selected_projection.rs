    let free = __SELECTED_FREE__ { __PORT_LEFT_SELECTOR__: ja, __PORT_RIGHT_SELECTOR__: jb };
    assert(__SELECTED_PRE__(left, right, free));
    __SELECTED_CERT__(left, right, free);
    let a = __EXEC__(left);
    let b = __EXEC__(right);
    assert(__SELECTED_POST__(a, b, free));
    assert(TS::tensor3d_shape(a.__PORT_OUTPUT__, qa.len(), h, __D__));
    assert(TS::tensor3d_shape(b.__PORT_OUTPUT__, qb.len(), h, __D__));
    assert forall|r: int, g: int, c: int|
        0 <= r < 1 && 0 <= g < h && 0 <= c < __D__ implies
            (#[trigger] a.__PORT_OUTPUT__[ja + r][g][c]) == b.__PORT_OUTPUT__[jb + r][g][c] by {
        assert(a.__PORT_OUTPUT__[free.__PORT_LEFT_SELECTOR__ + r][0 + g][0 + c]
            == b.__PORT_OUTPUT__[free.__PORT_RIGHT_SELECTOR__ + r][0 + g][0 + c]);
    }
    TL::lemma_merge_last_axis_region_equality(a.__PORT_OUTPUT__, b.__PORT_OUTPUT__, ja, jb, 1, h, __D__);
    assert(TL::merge_last_axis(a.__PORT_OUTPUT__).subrange(ja, ja + 1)[0]
        == TL::merge_last_axis(b.__PORT_OUTPUT__).subrange(jb, jb + 1)[0]);
