# make_animation_with_arrows.jl

# 1. Load necessary packages
using DifferentialEquations
using Plots

# 2. Define the dynamical system
# u = [x, y], p = [eps, L]
function van_der_pol!(du, u, p, t)
    x, y = u
    eps, L = p
    
    du[1] = y
    du[2] = -x - y * (eps + L * x^2)
end

# 3. Main function to generate and save the animation
function generate_animation()
    println("Setting up animation parameters...")
    
    # --- Simulation Parameters ---
    tspan = (0.0, 40.0)      # Time span
    L_const = 1.0            # Keep L constant
    eps_range = range(1.5, -1.5, length=120) # Sweep eps
    
    # Plot limits
    lims_x = (-3.5, 3.5)
    lims_y = (-4.0, 4.0)
    
    # Initial conditions
    u0_inner = [0.1, 0.1]
    u0_outer = [3.0, 0.0]
    
    # Output file name
    output_filename = "vdp_phase_plane_with_arrows.gif"
    # ---------------------------

    # --- Vector Field Grid Setup (Done ONCE) ---
    grid_density = 20
    x_range = range(lims_x[1], lims_x[2], length=grid_density)
    y_range = range(lims_y[1], lims_y[2], length=grid_density)
    
    # Create the 2D grid of sampling points
    # Note: Broadcasting is more efficient than meshgrid
    X_grid = [x for x in x_range, y in y_range]
    Y_grid = [y for x in x_range, y in y_range]
    # -------------------------------------------

    # Create the initial ODE problems
    p_initial = [eps_range[1], L_const]
    prob_inner = ODEProblem(van_der_pol!, u0_inner, tspan, p_initial)
    prob_outer = ODEProblem(van_der_pol!, u0_outer, tspan, p_initial)

    println("Generating $(length(eps_range)) frames... (this may take a minute)")
    
    # 4. The animation loop
    anim = @animate for eps_i in eps_range
        
        # --- Recalculate Vector Field (Done EVERY frame) ---
        U = Y_grid
        V = -X_grid .- Y_grid .* (eps_i .+ L_const .* X_grid.^2)
        
        # Normalize and scale for visual clarity
        M = sqrt.(U.^2 .+ V.^2) .+ 1e-9 # Add epsilon to avoid DivByZero
        scale_factor = 0.2
        U_norm = U .* scale_factor ./ M
        V_norm = V .* scale_factor ./ M
        # ---------------------------------------------------

        # 5. Plot the frame
        
        # A. Plot the vector field first as the base layer
        quiver(X_grid, Y_grid, quiver=(U_norm, V_norm),
               color = :grey, alpha = 0.5, arrowhead = 0.2,
               label = "", # No legend entry
               xlims = lims_x, ylims = lims_y,
               title = "Phase Plane (L = $L_const)\neps = $(round(eps_i, digits=2))",
               xlabel = "x(t)", ylabel = "y(t) = x'(t)")

        # B. Solve and plot the trajectories on top
        new_p = [eps_i, L_const]
        sol_inner = solve(remake(prob_inner, p=new_p), Tsit5(), saveat=0.1)
        sol_outer = solve(remake(prob_outer, p=new_p), Tsit5(), saveat=0.1)

        plot!(sol_inner, vars=(1, 2),
              label="u0 = [0.1, 0.1]", color=:blue, linewidth=2)
         
        plot!(sol_outer, vars=(1, 2),
              label="u0 = [3.0, 0.0]", color=:red, linewidth=2,
              legend=:bottomright)
              
        # C. Plot the fixed point
        scatter!([0], [0], color=:black, markersize=3, label="Fixed Point")
    end

    # 6. Save the final GIF
    gif(anim, output_filename, fps=20)
    
    println("✅ Animation saved as: $output_filename")
end

# 7. Run the main function
generate_animation()