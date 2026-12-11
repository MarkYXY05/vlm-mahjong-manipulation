"""One instruction per episode, shared by both controllers. Physical fixtures come from organized-v1."""
import copy

VERSION='ivory-jade-insert-withdraw-v2'
TASK_END='insert_withdraw'
def instruction(original):
    first,sep,rest=original.partition('. ')
    if not sep or not first.startswith('Pick up the isolated loose ') or 'insert it upright between' not in first:
        raise ValueError('Unrecognized work order opening: '+first)
    order=(first+'. If more space is needed, move a target boundary tile outward just enough for insertion. '
           'Release the incoming tile standing in the target gap. Immediately open the gripper fully, '
           'lift it straight up and away, and keep it clear for one second. '
           'Keep the inserted tile seated. Keep the other pair and background tiles upright and in place.')
    if 'amber' in rest:
        if 'return it' in rest:
            order+=(' If the amber blocker is in the way, park it temporarily. Return it to its starting '
                    'place before finishing and leave the open gripper clear.')
        elif 'leave it in place' in rest:
            order+=' Go around the amber blocker and leave it in place.'
        else:raise ValueError('Unrecognized obstacle instruction')
    return order

def active_order(source):
    e=copy.deepcopy(source)
    e['language']=instruction(e['language'])
    e['end_condition']=TASK_END
    e['conditional_stages']=[s for s in e.get('conditional_stages',[]) if s not in ('close','compact')]
    e['stage_sequence']=[s for s in e.get('stage_sequence',[]) if s not in ('close','compact')]
    return e
