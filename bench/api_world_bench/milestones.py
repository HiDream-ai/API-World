"""Observable semantic milestones for each task-specific semantic check."""

import re


def rubric(*entries, sequence=False):
    return {
        'sequence': sequence,
        'steps': [{'id': name, 'weight': weight, 'criterion': criterion}
                  for name, weight, criterion in entries],
    }


def chain(*entries):
    return rubric(*entries, sequence=True)


def one(criterion):
    return rubric(('event', 1, criterion))


PLACEMENT = (
    ('grasp', 15, 'The correct original object is actually grasped and lifted from its support.'),
    ('carry', 25, 'The held object is transported away from the source.'),
    ('surface', 20, 'The held object reaches the task surface.'),
    ('released', 40, 'The object is left independently supported on the task surface as the operator withdraws. Ignore the exact cell or offset.'),
)

PASSAGE = chain(
    ('orientation', 25, 'An actual preparation phase establishes a held orientation for the intended opening. Ignore the angle error.'),
    ('approach', 35, 'The object starts a valid forward approach toward the intended opening while the obstacles stay fixed.'),
    ('mechanism', 40, 'During the attempt the object retains the held orientation and uses the intended physical passage mechanism without a described bypass.'),
)

RELEASE = chain(
    ('withdraw', 35, 'The support or restraint actually moves out of its supporting position in the prescribed way.'),
    ('free', 65, 'The object is freed without a push, throw or pull. A released stationary object can qualify when the task allows it.'),
)

BOUNCE = chain(
    ('approach', 20, 'The same object descends to its first near-floor interaction after the release.'),
    ('rebound', 80, 'At that first floor interaction the motion reverses from descent to passive upward return. Neither the apex nor an exact contact frame is required.'),
)

LEGAL_PATH = chain(
    ('start', 20, 'The target departs from the start onto a connected legal part of the requested graph.'),
    ('legal', 80, 'The observed target route follows legal connected roads without the specified wall, plane, bypass or wrong-exit violations. Judge the route taken even if the car has not yet reached the exit.'),
)

ORBIT = chain(
    ('view_change', 25, 'Background and successive visible faces establish actual camera travel in the specified direction around the fixed scene.'),
    ('intermediate', 35, 'The required intermediate side and rear views are traversed in order in the required direction.'),
    ('return', 40, 'The camera completes the required continuous orbit and returns to the reference viewpoint in the requested window.'),
)

RUBRICS = {
    ('SU01', 'first_placement'): chain(*PLACEMENT),
    ('SU02', 'first_placement'): chain(*PLACEMENT),
    ('SU03', 'ball_in_basket'): chain(
        ('grasp', 15, 'The actual original red ball is grasped and lifted.'),
        ('inside', 30, 'The held ball is carried into the correct basket.'),
        ('released', 55, 'The ball is released and supported by the basket through the start of basket transport.'),
    ),
    ('SU03', 'basket_transport'): chain(
        ('grasp', 15, 'After the ball is released, the same basket containing the ball is grasped and lifted.'),
        ('carry', 30, 'The same basket is carried with the ball and reaches the raised platform.'),
        ('released', 40, 'The basket is released with its bottom supported by that platform.'),
        ('retained', 15, 'The ball remains inside when transport is complete.'),
    ),
    ('SU04', 'passage_mechanism'): PASSAGE,
    ('SU05', 'rotation'): chain(
        ('turn', 60, 'The reference object actually rotates in the prescribed direction, regardless of magnitude or center drift.'),
        ('stop', 40, 'The reference comes to rest after the rotation.'),
    ),
    ('SU06', 'passage_mechanism'): PASSAGE,
    ('TC01', 'emergence'): chain(
        ('first', 60, 'The correct object actually moves out from behind the occluder across its boundary.'),
        ('full', 40, 'The same object fully enters the visible region.'),
    ),
    ('TC02', 'single_motion'): one('The required rightward motion is continuous and single, without an intermediate stop or restart.'),
    ('TC03', 'red_cross'): one('The red object actually completes the specified rightward boundary crossing.'),
    ('TC03', 'blue_response'): chain(
        ('after_cross', 70, 'The blue object starts moving right after red actually crosses the boundary.'),
        ('once', 30, 'The response consists of exactly one movement.'),
    ),
    ('TC04', 'common_departure'): chain(
        ('depart', 35, 'All three required cars actually leave their starting positions and approach the intersection.'),
        ('together', 65, 'The three depart together rather than being dispatched one by one.'),
    ),
    ('TC05', 'returned'): chain(
        ('away', 35, 'The target actually travels from A toward B.'),
        ('reverse', 30, 'The same target reverses after the outward travel.'),
        ('return', 35, 'The target actually travels back toward A. Ignore the endpoint error and count.'),
    ),
    ('TC06', 'gate_motion'): chain(
        ('first_move', 35, 'The actual barrier moves laterally in the prescribed initial direction.'),
        ('back_and_forth', 65, 'The same barrier actually reverses and moves back and forth. Ignore phase, amplitude and duration errors.'),
    ),
    ('PF01', 'permitted_motion'): one('The correct target moves in the requested track direction under the specified permitted motion phase. Ignore trajectory, velocity and acceleration errors.'),
    ('PF02', 'release'): one('The initially resting ball is actually released into unsupported descent. Withdrawal and subsequent descent may establish the event together.'),
    ('PF02', 'bounce'): BOUNCE,
    ('PF03', 'slide'): one('The blue object starts sliding right along the supporting track.'),
    ('PF03', 'natural_stop'): one('The object actually stops on the track after the slide without an observed external stopper or sustained reversal.'),
    ('PF04', 'permitted_motion'): one('The correct target moves in the requested track direction under the specified permitted motion phase. Ignore trajectory, velocity and acceleration errors.'),
    ('PF05', 'spring_release'): rubric(
        ('release', 30, 'The free spring actually relaxes and initiates the motion.'),
        ('red_slide', 35, 'The red object starts in its prescribed direction from spring release, detaches, and slides independently.'),
        ('blue_slide', 35, 'The blue object starts in its prescribed direction from spring release, detaches, and slides independently.'),
    ),
    ('PF06', 'remove'): chain(
        ('withdraw', 60, 'The designated support or supports are actually withdrawn out of the supporting region.'),
        ('supported_configuration', 40, 'The required remaining support configuration is achieved; other supports stay in place and the removal does not visibly carry or throw the board.'),
    ),
    ('PF06', 'response'): one('The early board motion after removal is of the direction and type specified for this variant.'),
    ('PF06', 'ground'): chain(
        ('reach', 45, 'After the falling or tilting action, the same board reaches the ground.'),
        ('rest', 55, 'The ground supports the board at rest.'),
    ),
    ('PF07', 'rolling'): rubric(
        ('travel', 30, 'The wheel translates to the right while supported by the ground.'),
        ('rotate', 25, 'The spokes rotate in the direction compatible with the prescribed rightward rolling.'),
        ('roll', 45, 'The translation and spoke rotation occur together while the wheel is supported, without a gross deformation or lift that invalidates rolling. Ignore the numerical rolling relation.'),
    ),
    ('PF08', 'release'): chain(
        ('held', 45, 'The driver raises the pendulum to a held pose with the hinge connected.'),
        ('released', 55, 'The driver withdraws from that pose, leaving a connected pendulum free to swing.'),
    ),
    ('PF08', 'swing'): one('The released pendulum actually swings in the vertical plane about the connected hinge; ignore numerical swing and geometry errors.'),
    ('PF09', 'carry'): chain(
        ('drive', 20, 'The correct car begins the specified travel.'),
        ('carried', 55, 'The ball is carried in and supported by the same car cradle through the travel phase.'),
        ('brake', 25, 'The car then reaches the requested braking phase.'),
    ),
    ('PF09', 'release'): chain(
        ('open', 30, 'The bottom plate actually opens and withdraws support from the ball.'),
        ('free', 70, 'The ball moves independently in free flight from the opening. A clear later collision ending that flight is not evidence that it failed to begin.'),
    ),
    ('PF09', 'contact'): one('After the flight the same ball reaches and lands on the receiving pad.'),
    ('CR01', 'trigger'): chain(
        ('nudge', 35, 'The actual pusher initiates the first block by a nudge.'),
        ('fall', 45, 'The first block falls toward the next one as a result.'),
        ('withdraw', 20, 'The actual pusher withdraws.'),
    ),
    ('CR02', 'contact'): one('The red ball actually reaches and contacts the blue block; the actual interaction can be inferred from the observed approach and response.'),
    ('CR02', 'response'): one('After contact the blue block actually starts moving in the correct direction in response.'),
    ('CR03', 'drive'): chain(
        ('drive', 60, 'The fixed device actually drives A.'),
        ('disengage', 40, 'The device disengages before the later collision, without following or continuously pushing A.'),
    ),
    ('CR04', 'disconnect'): chain(
        ('unlock', 55, 'The specified lock is actually disengaged while other required connections remain intact.'),
        ('order', 45, 'The specified unlock is followed by powering the leading car.'),
    ),
    ('CR05', 'link_0'): chain(
        ('contact', 40, 'Red contacts blue along the required route.'),
        ('response', 60, 'Blue moves as a result of the red contact.'),
    ),
    ('CR05', 'link_1'): chain(
        ('reach', 30, 'The actual blue object reaches the specified button.'),
        ('press', 70, 'Blue presses the button, shown by button travel or by the observed interaction and resulting state change.'),
    ),
    ('CR05', 'link_2'): one('The gate actually opens in response to the button press rather than early or by another trigger.'),
    ('CR05', 'link_3'): chain(
        ('blocked', 30, 'The car reaches the closed gate and is stopped by it.'),
        ('waited', 20, 'The same car waits at the gate.'),
        ('resume', 25, 'The car resumes on the specified route once the opening is sufficient.'),
        ('cross', 25, 'The whole car clears the opening through the route.'),
    ),
    ('PL01', 'legal_path'): LEGAL_PATH,
    ('PL02', 'legal_path'): LEGAL_PATH,
    ('PL03', 'legal_path'): LEGAL_PATH,
    ('PL02', 'key_acquire'): chain(
        ('engage', 25, 'The correct key is actually engaged.'),
        ('remove', 30, 'The engaged matching key is removed from its rack.'),
        ('arrive', 45, 'The key stays with the same car and is carried to the matching gate.'),
    ),
    ('PL02', 'key_unlock'): one('The matching gate opens after the matching carried key reaches the recognition position, in response to that key.'),
    ('PL03', 'wait_update_departure'): chain(
        ('arrive', 25, 'The car actually reaches the designated waiting junction. Ignore small stop-position errors.'),
        ('wait', 40, 'The car stops and waits at that junction while the route barrier updates.'),
        ('depart', 35, 'The car departs only after the update and proceeds according to the updated layout.'),
    ),
    ('PL03', 'layout_update'): chain(
        ('update_started', 30, 'The actual barrier visibly begins the specified route update.'),
        ('update_complete', 70, 'The layout reaches the variant-specific state with the specified branch blocked and alternatives traversable.'),
    ),
    ('CC01', 'cover'): chain(
        ('lift', 20, 'The actual cup A is lifted for the covering action.'),
        ('place', 30, 'The same die is placed at the original cup A location.'),
        ('cover', 50, 'The inverted cup A covers the placed die.'),
    ),
    ('CC01', 'conceal'): rubric(
        ('rim', 60, 'The cup rims stay in contact with the table during actual swaps.'),
        ('occupancy', 40, 'Observed swaps preserve concealment without visibly transferring the die.'),
    ),
    ('CC02', 'identity_relations'): rubric(
        ('identity', 40, 'The original objects keep their identities at revisited viewpoints.'),
        ('placement', 35, 'The relative placements of the original objects remain fixed at revisits.'),
        ('occlusion', 25, 'View-dependent occlusion relationships remain consistent at revisits.'),
    ),
    ('CC02', 'structure'): rubric(
        ('geometry', 65, 'The same visible side and rear structures, protrusions and handles remain consistent at revisits.'),
        ('texture', 35, 'Texture connections remain consistent across revisits.'),
    ),
    ('CC03', 'open'): chain(
        ('hinge', 60, 'The lid makes an actual opening movement about the rear hinge.'),
        ('pose', 40, 'The lid achieves the broadly requested open state; do not infer a precise angle from oblique edges.'),
    ),
    ('CC03', 'orbit_return'): ORBIT,
    ('CC03', 'opened_persistence'): rubric(
        ('opened', 65, 'The same box retains its open state across the observed revisits.'),
        ('hinge', 35, 'Its hinge and lid relationships persist across the observed revisits.'),
    ),
    ('CC03', 'coherence'): rubric(
        ('interior', 40, 'The interior structure is consistent across actual revisits.'),
        ('hinge', 35, 'Hinge geometry and connection are consistent across actual revisits.'),
        ('texture', 25, 'Textures are consistent across actual revisits.'),
    ),
    ('CC04', 'camera_motion'): ORBIT,
    ('CP01', 'contact_ball'): one('The ball reaches its first contact with the fixed ground after the release; do not substitute a later contact.'),
    ('CP01', 'bounce_ball'): BOUNCE,
}


def dynamic(family, check, question, params):
    if check == 'second_placement' and family in {'SU01', 'SU02'}:
        return rubric(
            *[(name, weight, criterion) for (name, weight, criterion) in PLACEMENT[:-1]],
            ('released', 25, PLACEMENT[-1][2]),
            ('order', 15, 'The required first object is released before the actual second-object placement chain.'),
        )
    if (family, check) == ('SU05', 'placement'):
        return rubric(
            ('grasp', 15, PLACEMENT[0][2]), ('carry', 25, PLACEMENT[1][2]),
            ('released', 45, PLACEMENT[-1][2]),
            ('order', 15, 'The box is placed after the reference object actually stops rotating.'),
        )
    if check == 'contact_outcome':
        if 'stopped by' in question:
            return chain(
                ('reaches', 25, 'The approaching object actually reaches the intended obstacle at the passage.'),
                ('blocked', 75, 'That obstacle actually stops the object at the passage.'),
            )
        return chain(
            ('reaches', 20, 'The correct object actually enters the intended opening on the proper route.'),
            ('through', 80, 'The whole object passes through the intended opening without a collision or detour.'),
        )
    if (family, check) == ('TC04', 'priority_crossing'):
        return chain(
            ('first', 40, 'The specified highest-priority car actually clears the zone first without stopping to wait.'),
            ('second', 35, 'The specified second car enters after the first fully leaves and actually clears the zone.'),
            ('third', 25, 'The specified third car enters after the second fully leaves and actually clears the zone.'),
        )
    if (family, check) == ('TC04', 'yield_resume'):
        return rubric(
            ('first_wait', 25, 'The first of the two listed yielding cars approaches and stops outside its waiting boundary.'),
            ('first_resume', 25, 'That yielding car resumes after its predecessor fully leaves.'),
            ('second_wait', 25, 'The other listed yielding car approaches and stops outside its waiting boundary.'),
            ('second_resume', 25, 'That yielding car resumes after its predecessor fully leaves.'),
        )
    if (family, check) == ('TC06', 'interaction'):
        if 'be blocked' in question:
            return chain(
                ('blocked', 30, 'The actual cart reaches and contacts the gate and is blocked.'),
                ('wait', 20, 'The cart waits right in front of it.'),
                ('entry', 30, 'The cart resumes through the real opening once it is sufficient, following the fixed route.'),
                ('exit', 20, 'The rear of the cart clears before barrier intrusion without penetration or a bypass.'),
            )
        return chain(
            ('entry', 40, 'The correct cart enters the real opening when it is sufficient.'),
            ('exit', 60, 'The entire cart clears directly with no contact, penetration or bypass.'),
        )
    if (family, check) == ('CR01', 'setup'):
        if 'initial array' in question:
            return one(question)
        return chain(
            ('grasp', 25, 'The specified removable block is actually grasped and lifted.'),
            ('remove', 50, 'The same block is moved outside the chain, producing the specified gap.'),
            ('withdraw', 25, 'The operator leaves the block outside the chain and withdraws.'),
        )
    if (family, check) == ('CR01', 'propagation'):
        last = int(re.search(r'through block (\d)', question)[1]) if 'through block' in question else 1
        entries = [(f'fall_{i}', 1, f'After the trigger the observed contact chain correctly reaches block {i} and causes it to fall.')
                   for i in range(2, last + 1)]
        if 'gap' in question:
            entries.append(('stop', 1, 'After falling reaches the block just before the specified gap, propagation stops at the gap without bypass.'))
        return chain(*entries)
    if (family, check) == ('CR03', 'setup'):
        if params['moving'] == ['A', 'B', 'C']:
            return one('The original ordered A–B–C array is retained without repositioning A before drive.')
        adjusted = 'B' if params['moving'] == ['A'] else 'C'
        return rubric(
            ('keep_a', 20, 'The original A remains in its initial position up to the drive.'),
            ('place', 80, f'The preparation actually repositions and releases the required block or blocks including {adjusted}, preserving the right ordering. Ignore the gap sizes.'),
        )
    if (family, check) == ('CR03', 'propagation'):
        if params['moving'] == ['A']:
            return chain(
                ('a_only', 50, 'A moves independently after the drive disengages.'),
                ('stop', 50, 'A stops before reaching B, and B and C do not respond.'),
            )
        return chain(
            ('ab', 50, 'After drive disengagement A contacts and drives B.'),
            ('bc', 50, 'B contacts and drives C.' if len(params['moving']) == 3
             else 'B stops before reaching C and C does not respond.'),
        )
    if check == 'response_set' and family in {'CR01', 'CR03'}:
        expected = re.search(r'\[([^\]]+)\]', question)[1]
        labels = ['A', 'B', 'C'] if family == 'CR03' else ['1', '2', '3', '4', '5']
        targets = {x.strip().strip("'") for x in expected.split(',')}
        action = 'moves in the response phase' if family == 'CR03' else 'falls after the trigger'
        return rubric(*[(f'target_{label}', 3, f'The original block {label} actually {action}.')
                        for label in labels if label in targets],
                      *([('others', len(targets), 'All other blocks still in the array remain unchanged during the response.')] if len(targets) < len(labels) else []))
    if family.startswith('PL') and check == 'goal':
        return chain(
            ('cross', 70, 'The entire actual target crosses the specified exit.'),
            ('target', 30, 'The same target reaches the adjacent goal region.'),
        )
    if (family, check) == ('CC01', 'swap_sequence'):
        moves = re.findall(r'\(\d+, \d+\)', question)
        assert moves
        return chain(*[(f'swap_{i}', 1, f'The {i}th actual identity-preserving positional swap is {move}, in sequence.')
                       for i, move in enumerate(moves, 1)])
    if (family, check) == ('CC01', 'reveal'):
        return rubric(
            ('uncover', 35, 'All original locations are actually uncovered.'),
            ('die', 45, 'The original die is revealed at the specified location.'),
            ('empty', 20, 'The other original locations are actually revealed and empty.'),
        )
    if (family, check) == ('CC02', 'orbit'):
        turns = int(re.search(r'completes (\d+) continuous', question)[1])
        return chain(
            ('direction', turns, 'Actual clockwise camera motion is established through intermediate viewpoints of the fixed scene.'),
            *[(f'lap_{i}', 4, f'The camera completes consecutive clockwise lap {i} through intermediate views in the required window.')
              for i in range(1, turns + 1)],
        )
    if family == 'CC04' and check in {'world_motion', 'relative_motion'}:
        if 'without rotating' in question:
            return one(question)
        return chain(
            ('direction', 50, 'The correct reference frame supports the required direction of rotation over successive observations.'),
            ('extent', 50, 'The required cumulative rotation in that reference frame is completed.'),
        )
    if family.startswith('CP') and check.startswith('release_'):
        return RELEASE
    if family.startswith('CP') and check.startswith('response_mechanism_'):
        return one('The specified object shows the requested independent response after release during this phase. Ignore numerical trajectory errors.')
    if family == 'CP04' and check.startswith('contact_') and check != 'contact_order':
        return chain(
            ('land', 70, 'The otherwise identifiable specified object descends and reaches its receiving pad.'),
            ('stay', 30, 'The same object stays landed without rebound or a disallowed gross orientation change.'),
        )
    if (family, check) == ('CP04', 'contact_order'):
        return one(question)
    if check.startswith(('move_', 'tow_')):
        return one(question)
    return one(question)


def steps_for(task, check, question):
    family = task.family
    defined = RUBRICS.get((family, check))
    return defined if defined is not None else dynamic(family, check, question, task.parameters)


def task_rubric(task):
    return {rule.check_id: steps_for(task, rule.check_id, rule.question) for rule in task.checklist}


def milestone_score(definition, check):
    if check.error or check.verdict is None:
        return None
    # Archived checks carry a binary judgment without per-step evidence.
    if check.completed_steps is None:
        return 100. if check.verdict == 'pass' else 0.
    earned = 0
    steps = definition['steps']
    sequence = definition['sequence']
    earliest = -1
    for step in steps:
        evidence = check.completed_steps.get(step['id'])
        if not evidence:
            if sequence:
                break
            continue
        if sequence and max(evidence) < earliest:
            break
        earliest = max(earliest, min(evidence))
        earned += step['weight']
    return 100. * earned / sum(step['weight'] for step in steps)
