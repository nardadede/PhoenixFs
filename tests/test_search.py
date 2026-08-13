import pytest

from src.phoenixFs.recovery.search import iter_candidate_slot_orders


def test_iter_candidate_slot_orders_keeps_endpoints_and_permutes_middle_slots():
    assert tuple(
        iter_candidate_slot_orders(
            block_count=4,
            soi_slot=0,
            eoi_slot=3,
            max_blocks=3,
        )
    ) == (
        (0, 3),
        (0, 1, 3),
        (0, 2, 3),
    )


def test_iter_candidate_slot_orders_supports_same_slot_markers():
    assert tuple(
        iter_candidate_slot_orders(
            block_count=3,
            soi_slot=1,
            eoi_slot=1,
            max_blocks=3,
        )
    ) == ((1,),)


def test_iter_candidate_slot_orders_clamps_maximum_to_arena_size():
    orders = tuple(
        iter_candidate_slot_orders(
            block_count=3,
            soi_slot=0,
            eoi_slot=2,
            max_blocks=10,
        )
    )

    assert orders == ((0, 2), (0, 1, 2))


@pytest.mark.parametrize(
    ("block_count", "soi_slot", "eoi_slot", "max_blocks"),
    [
        (0, 0, 0, 1),
        (3, 0, 2, 0),
        (3, -1, 2, 3),
        (3, 0, 3, 3),
    ],
)
def test_iter_candidate_slot_orders_rejects_invalid_inputs(
    block_count,
    soi_slot,
    eoi_slot,
    max_blocks,
):
    with pytest.raises(ValueError):
        tuple(
            iter_candidate_slot_orders(
                block_count=block_count,
                soi_slot=soi_slot,
                eoi_slot=eoi_slot,
                max_blocks=max_blocks,
            )
        )
