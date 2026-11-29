using JuMP, Ipopt
using LinearAlgebra

function day_ahead_dispatch(h)

    P = 2 * [0.11  0      0;
             0     0.085  0;
             0     0      0.1225]

    Q = [5, 1.2, 1]
    A = [0, 0, 0]
    B = [250, 300, 270]
    G = [1, 1, 1]

    model = JuMP.Model(Ipopt.Optimizer)

    @variable(model, x[1:3])

    @constraint(model, A .<= x .<= B)
    @constraint(model, G' * x == h)

    @objective(model, Min, (1/2) * x' * P * x + Q' * x)

    set_silent(model)
    optimize!(model)

    generation = value.(x)
    total_cost = objective_value(model)

    return generation, total_cost
end

function real_time_dispatch(p_DA, p_RT; kup = 1.0, kdown = 1.0)

    B = [250, 300, 270]

    a = 2 * [0.11, 0.085, 0.1225]
    c = [5.0, 1.2, 1.0]
    cup = kup .* c
    cdown = kdown .* c

    delta = Pg_RT - sum(p_DA)
    dup = max(delta, 0.0)
    ddown = max(-delta, 0.0)

    model = Model(Ipopt.Optimizer)
    @variable(model, rup[1:3] >= 0)
    @variable(model, rdown[1:3] >= 0)
    @constraint(model, sum(rup) == dup)
    @constraint(model, sum(rdown) == ddown)
    @constraint(model, [i=1:3], rup[i] <= B[i] - p_DA[i])
    @constraint(model, [i=1:3], rdown[i] <= p_DA[i])
    @expression(model, p_RT[i=1:3],p_DA[i] + rup[i] - rdown[i] )
    @objective(model, Min,sum(a[i] * (p_DA[i] + rup[i] - rdown[i])^2 for i in 1:3) + cup' * rup + cdown' * rdown)

    set_silent(model)
    optimize!(model)

    rup_opt = value.(rup)
    rdown_opt = value.(rdown)
    total_cost = objective_value(model)

    return rup_opt, rdown_opt, total_cost
end