// A page is safe to recycle when it is a resident provenance leaf with
// no live references. Children precede parents in the cached queue, so
// the scheduler can select the head in constant time.

use super::types::CacheScheduler;
use crate::{types::{BlockId}};
use vstd::prelude::*;

verus! {

pub open spec fn cached_head_policy_selects(
    cs: &CacheScheduler,
    bid: BlockId,
) -> bool {
    cs.cached_queue.head == Some(bid)
}

pub proof fn lemma_cached_head_policy_selects_eligible(
    cs: &CacheScheduler,
    bid: BlockId,
)
    requires
        super::free_queue_valid(cs),
        cached_head_policy_selects(cs, bid),
    ensures
        super::zero_ref_provenance_leaf(cs, bid),
{
    super::lemma_cached_queue_head_is_leaf(cs);
}

pub fn select_cached_eviction_candidate(
    cs: &CacheScheduler,
) -> (out: Option<BlockId>)
    requires
        super::free_queue_valid(cs),
    ensures
        out == cs.cached_queue.head,
        match out {
            Some(bid) => cached_head_policy_selects(cs, bid)
                && super::zero_ref_provenance_leaf(cs, bid),
            None => forall|bid: BlockId| !super::zero_ref_cached_page(cs, bid),
        },
{
    match cs.cached_queue.head {
        Some(bid) => {
            proof {
                lemma_cached_head_policy_selects_eligible(cs, bid);
            }
            Some(bid)
        },
        None => {
            assert(cs.cached_queue.order@.len() == 0);
            assert forall|bid: BlockId| !super::zero_ref_cached_page(cs, bid) by {
                if super::zero_ref_cached_page(cs, bid) {
                    assert(super::free_queue_membership_valid(cs));
                    assert(cs.cached_queue.order@.contains(bid));
                }
            }
            None
        },
    }
}

} // verus!
