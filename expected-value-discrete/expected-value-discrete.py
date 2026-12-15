def expected_value_discrete(x, p):
    total = 0.0
    for outcome, probability in zip(x, p):
        total += outcome * probability
    return total
