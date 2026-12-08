
import numpy as np
import matplotlib.pyplot as plt
import decision_model as model


# # TWO TARGET CASE FROM PAPER
target_locs = np.array([[4.33,2.5],[4.33,-2.5]]) # (x,y) coordinates

# THREE TARGET FLY CASE FROM PAPER
# target_locs = np.array([[5.0000,  0.0000],
# [3.8302,  3.2139],
# # [0.8682,  4.9240],
# # [-2.5000, 4.3301],
# # [-4.6985, 1.7101],
# # [-4.6985, -1.7101],
# # [-2.5000, -4.3301],
# # [0.8682,  -4.9240],
# [3.8302,  -3.2139]])

target_x = [loc[0] for loc in target_locs]
target_y = [loc[1] for loc in target_locs]

num_targets = np.shape(target_locs)[0]
# --------------- FOUR TARGET CASE ---------------
# target_locs = np.array([[4.33,2.25],[4.33,-2.25],
#                         [4.33,0.75],[4.33,-0.75]])
focal_loc = (0,0)
focal_angle = 0
beta =10
# beta is the neural Boltzmann factor. The earlier parameterization used a
# temperature T=0.2 whose effective coupling was N_targets/T, so beta = N/0.2
# reproduces it: 15 for the 3-target case active above (10 -- the model
# default -- for two targets, 20 for four).
targets = model.Targets(locs=target_locs, geom_name=None)
# targets = model.Targets(locs=target_locs, geom_name='circle', r=0.5)
percep_model = model.PerceptionModel(targets, focal_loc, focal_angle,
                                     neural_angle_dist=None, 
                                     angle_weight=None)


neur_model = model.NeuralBandModel(percep_model, beta=beta)
neur_model.rng = np.random.default_rng(seed = 3)

J = np.zeros((num_targets, num_targets), dtype = float)
dtau = 0.1
epsilon = 1e-3
dt = 0.1
# kappa = 4.5
kappa = 4.5
# V=0.3
V = 0.3
sigma = 0
neural_sigma = 0.1
r = 0.4
brain_limit = 1000


# plt.ion()
# fig, ax = plt.subplots()
# # target_plot = ax.plot(target_locs)
# focal_plot = ax.plot([], [], 'b-o') 
# focal_plot.append(focal_loc)

# This is the update of someones location
for times in range(50):
    # import pdb; pdb.set_trace()
    print(times)
    percep_model.focal_loc = focal_loc
    percep_model.focal_angle = focal_angle
    n_0 = percep_model.get_neural_signals()[1]
    n_1 = np.zeros(num_targets)
    count=0
    close = np.zeros(num_targets)
    focal_locs = [percep_model.focal_loc]
    while np.linalg.norm(close)<0.5:
        angles = targets.get_angles_to_targets(percep_model.focal_loc, percep_model.focal_angle)
        neural_noise = neural_sigma*neur_model.rng.normal(size = num_targets)
        # import pdb; pdb.set_trace()
        n_0 += neural_noise
        n_1 = np.zeros(num_targets)
        count = count+1
        noise = sigma*neur_model.rng.normal()
        headcount=0
        for i in range(num_targets):
            for k in range(num_targets):
                J[i,k] = np.cos(angles[i]-angles[k])

        while np.linalg.norm(n_0-n_1) > epsilon:
            while headcount < 50:
                if headcount !=0:
                    n_0=n_1.copy()
                headcount = headcount+1
                n_1 = (dtau)/(num_targets*(1+np.exp(-2*beta*(J@n_0))))-(dtau-1)*n_0
                if headcount >brain_limit:
                    break
            if headcount !=0:
                n_0=n_1.copy()
            headcount = headcount+1
            n_1 = (dtau)/(num_targets*(1+np.exp(-2*beta*(J@n_0))))-(dtau-1)*n_0
            if headcount >brain_limit:
                break
        print(headcount)
        # if headcount >brain_limit:
        #     break
        # else:
        #     headcount=0
        # import pdb; pdb.set_trace()
        gamma = np.sum(n_1*np.exp(1j*angles))
        dtheta = kappa*abs(gamma)*np.sin(np.angle(gamma)/2)
        turn = dtheta*dt + noise
        theta = percep_model.focal_angle + turn
        percep_model.focal_angle = percep_model.focal_angle + turn
        # One issue is that percep_model.focal_angle is not getting updated
        mv_vec = V*dt*np.array([np.cos(percep_model.focal_angle),np.sin(percep_model.focal_angle)])
        percep_model.focal_loc += mv_vec
        # if percep_model.focal_loc[0] > 4.5:
        #     import pdb; pdb.set_trace()

        focal_locs.append(percep_model.focal_loc.copy())
        dist = np.array([np.linalg.norm(percep_model.focal_loc-target) for target in target_locs])
        true = np.where(dist < r)
        close[true] = 1
        
        # focal_plot.append(focal_loc)
        
        # ax.relim()
        # ax.autoscale_view()
        
        # plt.pause(0.1)

        if count > 2000:
            # import pdb; pdb.set_trace()
            break
    foc_x = [loc[0] for loc in focal_locs]
    foc_y = [loc[1] for loc in focal_locs]

    plt.plot(foc_x,foc_y, '-', color = 'blue', alpha = 0.5)

plt.plot(target_x, target_y, 'o')
# plt.ioff()
plt.show()