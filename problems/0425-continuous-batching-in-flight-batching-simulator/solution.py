import torch  # Provides tensors and tensor operations.


def continuous_batching_sim(
    arrival_times: torch.Tensor,  # When each request arrives.
    tokens_needed: torch.Tensor,  # How many tokens each request needs.
    max_batch_size: int,          # How many requests can generate at once.
) -> dict:                        # Return the four metrics in a dictionary.
    if max_batch_size <= 0:  # The batch needs at least one slot.
        raise ValueError("max_batch_size must be positive")

    num_requests = arrival_times.numel()  # Count the requests.
    if num_requests == 0:  # With no requests, return zero for every metric.
        return {
            "total_time": 0,
            "avg_latency": 0.0,
            "avg_ttft": 0.0,
            "throughput": 0.0,
        }

    arrivals = arrival_times.tolist()  # Convert arrival times to a Python list.

    # Sort request IDs by their arrival times. Ties keep their input order.
    # For arrivals [5, 0, 3], the order of IDs is [1, 2, 0].
    pending = sorted(range(num_requests), key=arrivals.__getitem__)

    remaining = tokens_needed.clone()           # Copy the counts so we can decrease them.
    first_token_times = [None] * num_requests   # None means no token has been generated yet.
    finish_times = [0] * num_requests           # Fill in each entry when its request finishes.

    active = []       # IDs of requests currently generating tokens.
    next_request = 0  # Index into pending for the next request to admit.
    time = 0          # Start the simulation clock at zero.

    # Keep going while any request is active or still waiting to be admitted.
    while active or next_request < num_requests:
        if not active:  # With nobody generating, skip any idle time.
            time = max(time, arrivals[pending[next_request]])

        # Add requests as long as there is a free slot and someone left to admit.
        while next_request < num_requests and len(active) < max_batch_size:
            request = pending[next_request]  # Get the next request's ID.
            if arrivals[request] > time:     # Has this request arrived yet?
                break                        # If it arrives later, stop filling for now.
            active.append(request)           # Give it a slot in the batch.
            next_request += 1                # Move to the next position in pending.

        time += 1               # Advance to the end of one decode step.
        remaining[active] -= 1  # Every active request produces one token.

        still_active = []  # Collect requests that need another step.
        for request in active:  # Check each request that just generated a token.
            if first_token_times[request] is None:  # Was this its first token?
                first_token_times[request] = time - 1   # Record when that token arrived.

            if remaining[request].item() == 0:  # Has it generated all its tokens?
                finish_times[request] = time -1     # Record when it finished.
            else:
                still_active.append(request)  # Keep its slot for the next step.

        active = still_active  # Drop finished requests, freeing their slots.

    return {
        "total_time": time,  # The clock when the last request finishes.
        "avg_latency": round(sum(
            finish - arrival  # Time from arrival to the last token.
            for finish, arrival in zip(finish_times, arrivals)
        ) / num_requests, 4),
        "avg_ttft": round(sum(
            first - arrival  # Time from arrival to the first token.
            for first, arrival in zip(first_token_times, arrivals)
        ) / num_requests, 4),
        "throughput": round(tokens_needed.sum().item() / time, 4),  # Tokens per time unit.
    }