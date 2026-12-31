"""Source checks at the vLLM waiting-queue integration boundary."""
import inspect


def check_waiting_queue(scheduler_cls) -> list[str]:
    """Return incompatibilities in the installed waiting-queue interface.

    Common builds select a queue first. Other builds take candidates directly
    from waiting. Both paths must use the wrapped peek and pop operations.
    """
    schedule = inspect.getsource(scheduler_cls.schedule)
    select = inspect.getsource(scheduler_cls._select_waiting_queue_for_scheduling)
    preempt = inspect.getsource(scheduler_cls._preempt_request)
    enqueue = inspect.getsource(scheduler_cls._enqueue_waiting_request)
    standard = ("request_queue = self._select_waiting_queue_for_scheduling()" in schedule
                and "request_queue.peek_request()" in schedule
                and "request = request_queue.pop_request()" in schedule)
    direct = ("self.waiting.peek_request()" in schedule
              and "self.waiting.pop_request()" in schedule)
    return [name for name, ok in (
        ("schedule() takes the next waiting request by peek_request()/pop_request() "
         "(via _select_waiting_queue_for_scheduling() or directly on self.waiting)",
         standard or direct),
        ("FCFS prefers skipped_waiting over waiting",
         "self.skipped_waiting or self.waiting or None" in select),
        ("a preempted request is prepended to waiting",
         "self.waiting.prepend_request(request)" in preempt),
        ("new requests enter waiting via add_request",
         "self.waiting.add_request(request)" in enqueue),
    ) if not ok]
