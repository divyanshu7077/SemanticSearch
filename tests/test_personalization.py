import numpy as np
import pytest

from semantic_search.personalization import InteractionStore, PersonalRecommender


def test_storage_persists_and_deduplicates(tmp_path):
    path = tmp_path / 'users.db'
    store = InteractionStore(path)
    user = store.create_user()
    other = store.create_user()
    store.record(user, 'a', 'like')
    store.record(user, 'a', 'like')
    store.record(other, 'b', 'bookmark')
    reopened = InteractionStore(path)
    assert reopened.exists(user)
    assert reopened.history(user) == [('a', 'like')]
    assert reopened.history(other) == [('b', 'bookmark')]
    assert reopened.popularity() == {'a': 3, 'b': 4}


@pytest.fixture
def engine():
    return PersonalRecommender(['a', 'b', 'c', 'd'], np.array([[1, 0], [.9, .1], [0, 1], [.1, .9]]))


def test_distinct_profiles_and_seen_exclusion(engine):
    assert engine.recommend([('a', 'like')], {}, 1)[1][0][0] == 'b'
    assert engine.recommend([('c', 'like')], {}, 1)[1][0][0] == 'd'
    assert 'a' not in dict(engine.recommend([('a', 'view')], {}, 10)[1])


def test_weights(engine):
    assert engine.recommend([('a', 'bookmark'), ('c', 'view')], {}, 1)[1][0][0] == 'b'
    assert engine.recommend([('a', 'view'), ('c', 'bookmark')], {}, 1)[1][0][0] == 'd'


def test_cold_start_and_filter(engine):
    assert engine.recommend([], {'c': 8, 'b': 2}, 1) == ('popular', [('c', 8.0)])
    assert engine.recommend([], {}, 1) == ('popular', [('a', 0.0)])
    assert engine.recommend([('a', 'like')], {}, 10, {'c'})[1][0][0] == 'c'
    assert engine.recommend([('a', 'like')], {}, 10, set())[1] == []
