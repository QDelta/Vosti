    __SIDE__ {
        __PORT_QUERY__: TL::split_last_axis(q, h, __D__),
        __PORT_KEYS__: TL::split_last_axis_3d(k, hkv, __D__),
        __PORT_VALUES__: TL::split_last_axis_3d(v, hkv, __D__),
        __PORT_PAGE_TABLE__: PL::rectangular_page_table(table, PL::page_table_width(table)),
        __PORT_QUERY_OFFSETS__: cu_q, __PORT_KEY_OFFSETS__: cu_k,
        __PORT_OUTPUT__: TL::tensor3d_allocation(q.len(), h, __D__, fill),
        __PORT_LOGSUMEXP__: TL::tensor2d_allocation(h, q.len(), fill),
        __PORT_SCALE__: scale, __PORT_MAX_QUERY__: max_q as int,
        __EXTENT_BATCH__: table.len() as int, __EXTENT_QUERY_HEADS__: h as int, __EXTENT_KV_HEADS__: hkv as int,
        __EXTENT_TABLE_WIDTH__: PL::page_table_width(table) as int,
        __EXTENT_PAGES__: k.len() as int, __PORT_TOTAL_KEYS__: cu_k[table.len() as int], __EXTENT_QUERY_TOKENS__: q.len() as int,
        __WINDOW_FIELD__
    }
