"""Explicit LR override after restoring AdamW moments and scheduler position."""
def apply_restored_lr(optimizer, scheduler, learning_rate):
    before = [group['lr'] for group in optimizer.param_groups]
    position = scheduler.last_epoch
    for group in optimizer.param_groups:
        group['lr'] = float(learning_rate)
        group['initial_lr'] = float(learning_rate)
    scheduler.base_lrs = [float(learning_rate)] * len(optimizer.param_groups)
    scheduler._last_lr = [float(learning_rate)] * len(optimizer.param_groups)
    assert scheduler.last_epoch == position
    return {'restored_lrs': before, 'actual_lrs': scheduler.get_last_lr(), 'scheduler_position':position}
