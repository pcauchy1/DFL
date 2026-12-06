using JuMP, Ipopt, LinearAlgebra, Plots, Colors

# Clear the terminal
print("\033c")

"""
Minimize:
    0.125 * ||x||^2 - 0.5*x[1] + 0.25*x[2]

Subject to:
    x[1] >= 0
    x[1] - x[2] <= 0
"""

# Objective function and gradient
f(x) = 0.125 * dot(x, x) - 0.5*x[1] + 0.25*x[2]

∇f(x) = [
    0.25*x[1] - 0.5
    0.25*x[2] + 0.25
]

# Constraint functions and their Jacobian
g(x) = [
    -x[1]
    x[1] - x[2]
]

∇g(x) = [
    -1.0   0.0
     1.0  -1.0
]

# Solve the original constrained optimization problem
function opt()
    model = Model(Ipopt.Optimizer)
    set_silent(model)

    @variable(model, x[1:2])

    @objective(
        model,
        Min,
        0.125 * (x[1]^2 + x[2]^2) - 0.5*x[1] + 0.25*x[2]
    )

    @constraint(model, -x[1] <= 0)
    @constraint(model, x[1] - x[2] <= 0)

    optimize!(model)

    return value.(x)
end

# Compute the nonnegative dual variables for the safe gradient flow.
# This minimizes:
#   0.5 * μ'*(J*J')*μ + (J*∇f(x) + α*g(x))'*μ
# subject to μ >= 0, where J is the constraint Jacobian.
function μ(x, α)
    J = ∇g(x)
    grad_f = ∇f(x)
    gx = g(x)

    H = J * J'
    q = J * grad_f + α * gx

    model = Model(Ipopt.Optimizer)
    set_silent(model)

    @variable(model, μ_var[1:2] >= 0)

    @objective(
        model,
        Min,
        0.5 * (
            H[1,1] * μ_var[1]^2 +
            2 * H[1,2] * μ_var[1] * μ_var[2] +
            H[2,2] * μ_var[2]^2
        ) +
        q[1] * μ_var[1] +
        q[2] * μ_var[2]
    )

    optimize!(model)

    return value.(μ_var)
end

# Optimal solution
x_opt = opt()

# Initial point
x₀ = [-1.0, 0.5]

# Controller parameters
η = 0.1
α = 1.0
iter_max = 500

# Unconstrained gradient descent
function unc_opt(x)
    x = copy(x)
    x_save = zeros(2, iter_max)

    for i in 1:iter_max
        x = x - η * ∇f(x)
        x_save[:, i] = x
    end

    return x, x_save
end

x_unc_opt, x_unc_save = unc_opt(x₀)

# Safe gradient flow optimization
function sgf_opt(x)
    x = copy(x)
    x_save = zeros(2, iter_max)

    for i in 1:iter_max
        x = x - η * (∇f(x) + ∇g(x)' * μ(x, α))
        x_save[:, i] = x
    end

    return x, x_save
end

x_sgf_opt, x_sgf_save = sgf_opt(x₀)

# Plot
purple = RGB(122/256, 30/256, 71/256)
blue = RGB(0/256, 39/256, 76/256)

plo = plot(
    frame = :box,
    ylabel = "",
    xlabel = "",
    xlims = (-1, 2.05),
    ylims = (-1.5, 1.5),
    legend = :bottomleft,
    aspect_ratio = :equal,
    xaxis = nothing,
    yaxis = nothing
)

# Feasible region: x[1] >= 0 and x[2] >= x[1]
con2(x) = max(x, 0)
plot!(
    -1:3,
    con2,
    fillrange = 2,
    color = purple,
    opacity = 0.5,
    label = false,
    lw = 2
)

# Objective-function level sets
f_contour(x, y) = 0.125 * (x.^2 + y.^2) - 0.5*x + 0.25*y

contourf!(
    -1:0.1:2.5,
    -1.5:0.1:1.5,
    f_contour,
    linewidth = 1,
    c = blue,
    opacity = 0.1,
    label = "",
    colorbar = false
)

# Unconstrained and safe-gradient-flow trajectories
plot!(
    x_unc_save[1, :],
    x_unc_save[2, :],
    label = "unconstrained",
    lw = 3,
    c = blue
)

plot!(
    x_sgf_save[1, :],
    x_sgf_save[2, :],
    label = "safe gradient flow",
    lw = 4,
    c = purple
)

# Mark the solutions
scatter!([x_opt[1]], [x_opt[2]], label = "constrained optimum", c = purple)
scatter!([x_unc_opt[1]], [x_unc_opt[2]], label = "unconstrained endpoint", c = blue)

plot!(plo, size = (500, 500))
