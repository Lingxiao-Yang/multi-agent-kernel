import pytest

from kernel_study.judge import symmetric


def record(first,second):
    return dict(status='ok',candidate={'median_ms':first},incumbent={'median_ms':1},
                confirmation=dict(candidate={'median_ms':second},incumbent={'median_ms':1}))


@pytest.mark.parametrize('results,winner',[
    ([record(.9,.9),record(1/.9,1/.9)],'left'),
    ([record(1.1,1.1),record(1/1.1,1/1.1)],'right'),
    ([record(.99,.99),record(.99,.99)],'unresolved'),
    ([record(.9,1.1),record(1/.9,1/.9)],'unresolved'),
    ([record(.9,.9),{'status':'incorrect'}],None),
])
def test_both_orientations_and_both_rounds_must_agree(results,winner):
    assert symmetric.summarize(results,1.01)['winner']==winner
