"""Synthetic training evidence only. No audio, renderer or session is needed."""
import unittest
from copy import deepcopy
from random import Random

from studio_policy import proposals


PITCHED = ('lead', 'pad', 'bass')
DRUMS = ('kick', 'snare', 'hats')


def bank(roles=PITCHED+DRUMS, size=3):
    current = {k: '0' for k in roles}
    choices = {k: [dict(id=str(i), name=k+str(i), kind='instrument', loss=i/size)
                   for i in range(size)] for k in roles}
    for k in roles:
        if k in DRUMS:
            for row in choices[k]:
                row['kitId'] = 'kit'+row['id']
    return current, choices


class PolicyTests(unittest.TestCase):
    def test_feedback_directs_first_pitched_voice(self):
        current, choices = bank()
        current['pad'] = '2'  # Cheap pad alternative should not beat an urgent lead.
        for metric, role in [('melody','lead'), ('harmony','pad'), ('bass','bass'),
                             ('bassCharacter','bass'), ('fullness','pad'), ('timbre','lead')]:
            with self.subTest(metric=metric):
                moves = proposals({'losses': {metric: .9}}, current, choices, [])
                self.assertEqual(moves[0], {role: '0' if role == 'pad' else '1'})

    def test_gates_raise_priority(self):
        current, choices = bank()
        for gate, role in [('lead','lead'), ('sustain','pad'), ('lowBalance','bass'),
                           ('kick','kick')]:
            with self.subTest(gate=gate):
                moves = proposals({'failed': [gate]}, current, choices, [])
                self.assertIn(role, moves[0])

    def test_first_two_cover_both_families_across_accepts_and_rejections(self):
        current, choices = bank()
        drums = {k: '1' for k in DRUMS}
        for metric, expected in [('drums', [drums, {'lead':'1'}]),
                                 ('melody', [{'lead':'1'}, drums])]:
            with self.subTest(metric=metric):
                feedback = {'losses': {metric: .9}}
                moves = proposals(feedback, current, choices, [current])
                self.assertEqual(moves[:2], expected)
                trial = {**current, **moves[0]}
                for parent in [trial, current]:
                    more = proposals(feedback, parent, choices, [current, trial])
                    self.assertEqual(more[0], expected[1])

    def test_kit_beats_cheaper_unrelated_hits(self):
        current, choices = bank(DRUMS)
        for k in DRUMS:
            choices[k][1]['kitId'] = k
        moves = proposals({}, current, choices, [])
        self.assertEqual(moves[0], {k:'2' for k in DRUMS})
        self.assertIn({k:'1' for k in DRUMS}, moves)

    def test_partial_kit_omits_already_matching_role(self):
        current, choices = bank(DRUMS)
        current['snare'] = '1'
        self.assertEqual(proposals({}, current, choices, [current])[0],
                         {'kick':'1', 'hats':'1'})

    def test_partial_active_kit_and_single_hit(self):
        current, choices = bank()
        parent = {k: current[k] for k in ('kick','hats')}
        moves = proposals({}, parent, choices, [])
        self.assertEqual(moves[0], {'kick':'1', 'hats':'1'})
        self.assertTrue(all(set(c) <= set(parent) for c in moves))
        self.assertEqual(proposals({}, {'snare':'0'}, choices, []),
                         [{'snare':'1'}, {'snare':'2'}])

    def test_unpaired_hits_and_empty_role(self):
        current, choices = bank(DRUMS)
        choices['hats'] = []
        for k in DRUMS:
            for row in choices[k]:
                row.pop('kitId')
        choices['kick'].pop()
        moves = proposals({}, current, choices, [])
        self.assertEqual(moves[0], {'kick':'1', 'snare':'1'})
        self.assertIn({'kick':'1', 'snare':'2'}, moves)
        self.assertFalse(any('hats' in c for c in moves))

    def test_rejected_assignments_are_skipped_until_exhaustion(self):
        current, choices = bank()
        moves = proposals({}, current, choices, [])
        history = [current] + [{**current, **c} for c in moves]
        self.assertEqual(proposals({'failed':['kick']}, current, choices, history), [])
        self.assertEqual(proposals({}, current, {}, []), [])
        self.assertEqual(proposals({}, {}, choices, []), [])
        self.assertEqual(proposals({}, *bank(size=1), []), [])

    def test_reconsider_voice_in_new_context(self):
        baseline, choices = bank(PITCHED, 2)
        rejected = {**baseline, 'lead':'1'}
        parent = {**baseline, 'bass':'1'}
        history = [baseline, rejected, parent]
        moves = proposals({}, parent, choices, history)
        self.assertIn({'lead':'1'}, moves)
        self.assertNotIn({'bass':'0'}, moves)
        history.append({**parent, 'lead':'1'})
        self.assertNotIn({'lead':'1'}, proposals({}, parent, choices, history))

    def test_complete_history_and_valid_candidates_required(self):
        current, choices = bank()
        for state in [{'lead':'1'}, {**current,'lead':1}, {**current,'hats':''}]:
            with self.assertRaises(ValueError):
                proposals({}, current, choices, [state])
        for values in [dict(id='0'), dict(id=2), dict(id=''), dict(loss=float('nan'))]:
            broken = deepcopy(choices)
            broken['bass'][1].update(values)
            with self.assertRaises(ValueError):
                proposals({}, current, broken, [])
        with self.assertRaises(ValueError):
            proposals({'losses':{'drums':float('inf')}}, current, choices, [])

    def test_deterministic_without_mutation(self):
        current, choices = bank()
        choices['lead'].reverse()
        args = ({'losses':{'melody':.7}}, current, choices, [current])
        before = deepcopy(args)
        moves = proposals(*args)
        self.assertEqual(moves[0], {'lead':'1'})
        self.assertEqual(before, args)
        self.assertEqual(moves, proposals(args[0], dict(reversed(current.items())),
                                          dict(reversed(choices.items())), args[3]))

    def test_randomized_unique_bounded_moves(self):
        random = Random(328)
        for _ in range(80):
            roles = random.sample(PITCHED+DRUMS, random.randint(1,6))
            current, choices = bank(roles, random.randint(2,20))
            for rows in choices.values():
                del rows[random.randrange(1,len(rows)+1):]
                random.shuffle(rows)
            history = [{k:random.choice(rows)['id'] for k, rows in choices.items()}
                       for _ in range(10)]
            feedback = {'losses': {'drums':random.random(), 'bass':random.random()}}
            moves = proposals(feedback, current, choices, history)
            seen = {tuple(s[k] for k in roles) for s in history+[current]}
            self.assertLessEqual(len(moves), 2*sum(map(len, choices.values())))
            for change in moves:
                self.assertTrue(change)
                for k, cid in change.items():
                    self.assertIsInstance(cid, str)
                    self.assertNotEqual(cid, current[k])
                    self.assertIn(cid, [r['id'] for r in choices[k]])
                state = tuple(change.get(k, current[k]) for k in roles)
                self.assertNotIn(state, seen)
                seen.add(state)


if __name__ == '__main__':
    unittest.main()
