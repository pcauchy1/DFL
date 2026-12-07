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
    @constraint(model, power_balance, G' * x == h)

    @objective(model, Min, (1/2) * x' * P * x + Q' * x)

    set_silent(model)
    optimize!(model)

    generation = value.(x)
    total_cost = objective_value(model)
    marginal_price = shadow_price(power_balance)

    generation[generation .<= 0.0001] .= 0

    return generation, total_cost, marginal_price
end

function real_time_dispatch(p_DA, p_RT; kup = 1.0, kdown = 1.0)

    B = [250, 300, 270]

    a = 2 * [0.11, 0.085, 0.1225]
    c = [5.0, 1.2, 1.0]
    cup = kup .* c
    cdown = kdown .* c

    delta = p_RT - sum(p_DA)
    dup = max(delta, 0.0)
    ddown = max(-delta, 0.0)

    model = JuMP.Model(Ipopt.Optimizer)
    @variable(model, rup[1:3] >= 0)
    @variable(model, rdown[1:3] >= 0)
    @constraint(model, up_balance, sum(rup) == dup)
    @constraint(model, down_balance, sum(rdown) == ddown)
    @constraint(model, [i=1:3], rup[i] <= B[i] - p_DA[i])
    @constraint(model, [i=1:3], rdown[i] <= p_DA[i])
    @expression(model, p_RT[i=1:3],p_DA[i] + rup[i] - rdown[i] )
    @objective(model, Min,
        sum(
            a[i] * (p_RT[i]^2 - p_DA[i]^2) +
            c[i] * (rup[i] - rdown[i]) +
            cup[i] * rup[i] +
            cdown[i] * rdown[i]
            for i in 1:3
        )
    )

    set_silent(model)
    optimize!(model)

    rup_opt = value.(rup)
    rdown_opt = value.(rdown)
    total_cost = objective_value(model)

    price_up = dup > 1e-8 ? shadow_price(up_balance) : NaN
    price_down = ddown > 1e-8 ? shadow_price(down_balance) : NaN

    rup_opt[rup_opt .<= 0.0001] .= 0
    rdown_opt[rdown_opt .<= 0.0001] .= 0

    return rup_opt, rdown_opt, total_cost, price_up, price_down
end

function make_day_ahead_dispatch()
    B = [250.0, 300.0, 270.0]
    P = 2 .* [0.11 0.0 0.0;
              0.0 0.085 0.0;
              0.0 0.0 0.1225]
    Q = [5.0, 1.2, 1.0]

    model = JuMP.Model(Ipopt.Optimizer)
    set_silent(model)

    @variable(model, 0 <= x[i=1:3] <= B[i])

    # The RHS will be updated for each demand value
    @constraint(model, power_balance, sum(x) == 0.0)

    @objective(model, Min, 0.5 * x' * P * x + Q' * x)

    function dispatch(h)
        set_normalized_rhs(power_balance, h)

        optimize!(model)

        generation = value.(x)
        total_cost = objective_value(model)
        marginal_price = shadow_price(power_balance)

        return generation, total_cost, marginal_price
    end

    return dispatch
end


function make_real_time_dispatch()

    B = [250, 300, 270]

    a = 2 * [0.11, 0.085, 0.1225]
    c = [5.0, 1.2, 1.0]

    model = JuMP.Model(Ipopt.Optimizer)
    set_silent(model)

    @variable(model, rup[1:3] >= 0)
    @variable(model, rdown[1:3] >= 0)

    @constraint(model, up_balance, sum(rup) == 0.0)
    @constraint(model, down_balance, sum(rdown) == 0.0)

    @constraint(model, up_limit[i=1:3], rup[i] <= 0.0)
    @constraint(model, down_limit[i=1:3], rdown[i] <= 0.0)

    function dispatch(p_DA, p_RT; kup=1.0, kdown=1.0)

        cup = kup .* c
        cdown = kdown .* c

        delta = p_RT - sum(p_DA)
        dup = max(delta, 0.0)
        ddown = max(-delta, 0.0)

        set_normalized_rhs(up_balance, dup)
        set_normalized_rhs(down_balance, ddown)

        for i in 1:3
            set_normalized_rhs(up_limit[i], B[i] - p_DA[i])
            set_normalized_rhs(down_limit[i], p_DA[i])
        end

        @objective(model, Min,
            sum(
                a[i] * ((p_DA[i] + rup[i] - rdown[i])^2 - p_DA[i]^2) +
                c[i] * (rup[i] - rdown[i]) +
                cup[i] * rup[i] +
                cdown[i] * rdown[i]
                for i in 1:3
            )
        )

        optimize!(model)

        rup_opt = value.(rup)
        rdown_opt = value.(rdown)
        total_cost = objective_value(model)

        price_up = dup > 1e-8 ? shadow_price(up_balance) : NaN
        price_down = ddown > 1e-8 ? shadow_price(down_balance) : NaN

        rup_opt[rup_opt .<= 0.0001] .= 0
        rdown_opt[rdown_opt .<= 0.0001] .= 0

        return rup_opt, rdown_opt, total_cost, price_up, price_down
    end

    return dispatch
end