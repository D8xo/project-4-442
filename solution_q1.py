p_burglary = {'+b': 0.001, '-b': 0.999}
p_earthquake = {'+e': 0.002, '-e': 0.998}
p_alarm = {
    ('+b', '+e'): {'+a': 0.95, '-a': 0.05},
    ('+b', '-e'): {'+a': 0.94, '-a': 0.06},
    ('-b', '+e'): {'+a': 0.29, '-a': 0.71},
    ('-b', '-e'): {'+a': 0.001, '-a': 0.999}
}
p_john = {
    '+a': {'+j': 0.90, '-j': 0.10},
    '-a': {'+j': 0.05, '-j': 0.95}
}
p_mary = {
    '+a': {'+m': 0.70, '-m': 0.30},
    '-a': {'+m': 0.01, '-m': 0.99}
}

def make_factors():
    factors = []

    f_b = {}
    for b, prob in p_burglary.items():
        f_b[(b,)] = prob
    factors.append((('B',), f_b))

    f_e = {}
    for e, prob in p_earthquake.items():
        f_e[(e,)] = prob
    factors.append((('E',), f_e))

    f_a = {}
    for (b, e), probs in p_alarm.items():
        for a, prob in probs.items():
            f_a[(b, e, a)] = prob
    factors.append((('B', 'E', 'A'), f_a))

    f_j = {}
    for a, j_probs in p_john.items():
        f_j[(a,)] = j_probs['+j']
    factors.append((('A',), f_j))

    f_m = {}
    for a, m_probs in p_mary.items():
        for m, prob in m_probs.items():
            f_m[(a, m)] = prob
    factors.append((('A', 'M'), f_m))

    return factors

def multiply_factors(vars1, f1, vars2, f2):
    shared = [v for v in vars1 if v in vars2]
    combined_vars = list(vars1) + [v for v in vars2 if v not in vars1]

    result = {}
    for assign1, prob1 in f1.items():
        for assign2, prob2 in f2.items():
            row1 = dict(zip(vars1, assign1))
            row2 = dict(zip(vars2, assign2))
            if any(row1[v] != row2[v] for v in shared):
                continue
            merged = tuple(row1.get(v, row2.get(v)) for v in combined_vars)
            result[merged] = prob1 * prob2
    return combined_vars, result

def sum_out(var, var_list, factor):
    remaining = [v for v in var_list if v != var]
    var_idx = var_list.index(var)

    result = {}
    for assignmnet, prob in factor.items():
        reduced = tuple(val for i, val in enumerate(assignmnet) if i != var_idx)
        result[reduced] = result.get(reduced, 0.0) + prob
    return remaining, result

def variable_elimination():
    factors = make_factors()
    elimination_order = ['M', 'E', 'A']

    for var in elimination_order:
        involved = [(fvars, ftable) for (fvars, ftable) in factors if var in fvars]
        remaining = [(fvars, ftable) for (fvars, ftable) in factors if var not in fvars]

        cur_vars, cur_table = involved[0]
        for next_vars, next_table in involved[1:]:
            cur_vars, cur_table = multiply_factors(cur_vars, cur_table, next_vars, next_table)
        cur_vars, cur_table = sum_out(var, cur_vars, cur_table)
        factors = remaining + [(cur_vars, cur_table)]
    
    final_vars, final_table = factors[0]
    for fvars, ftable in factors[1:]:
        final_vars, final_table = multiply_factors(final_vars, final_table, fvars, ftable)

    total = sum(final_table.values())
    result = {assign[0]: prob / total for assign, prob in final_table.items()}

    return result

def print_results(distribution):
    print("P(Burglary | JohnCalls = +j)")
    print("-" * 35)
    print(f"P(Burglary = +b | JohnCalls = +j) = {distribution['+b']:.6f}")
    print(f"P(Burglary = -b | JohnCalls = +j) = {distribution['-b']:.6f}")
    print("-" * 35)
    print(f"Sum = {distribution['+b'] + distribution['-b']:.6f}")

if __name__ == "__main__":
    distribution = variable_elimination()
    print_results(distribution)

