# Purpose :
#   Exercise 5.7.1 :
#       1. Redefine the model to be w2 * t_u ** 2 + w1 * t_u + b.
#           a) What parts of the training loop, and so on, need to change to
#              accommodate this redefinition?
#           b) What parts are agnostic to swapping out the model?
#               --> params, model(),lr
#           c) Is the resulting loss higher or lower after training?
#               --> w/ lr=1e-2, loss function quickly diverges
#               --> tensor(675.7944, grad_fn=<MeanBackward0>)
#                   tensor(333932.1250, grad_fn=<MeanBackward0>)
#                   tensor(1.6838e+08, grad_fn=<MeanBackward0>)
#               --> Had to drop the learning rate to 1e-4 w/ SGD optimizer to get
#                   non-diverging (i.e. going to nan) loss functions
#                       Epoch 500, Loss 10.708596
#                       Epoch 1000, Loss 8.642083
#                       Epoch 1500, Loss 7.171005
#                       Epoch 2000, Loss 6.123477
#                       Epoch 2500, Loss 5.377227
#                       Epoch 3000, Loss 4.845285
#                       Epoch 3500, Loss 4.465788
#                       Epoch 4000, Loss 4.194724
#                       Epoch 4500, Loss 4.000802
#                       Epoch 5000, Loss 3.861744
#           d) Is the actual result better or worse?
#               --> Worse
#
#   Problem setup :
#       Here we have two thermometers, one in known values (in Celcius) and the other
#       in unknown units.  It is important to note that the data t_c and t_u
#       are collected at the same points in time.
#
#       So basically, this model is providing the slope and offset of the 'unknown'
#       values.
#
#       Output of this code converges to : params = tensor([  5.3671, -17.3012])
#           Equation for converting Fareinheit to Celcius is
#            $$
#               T_{C}   &= (T_{F} - 32) \times \frac{5}{9} \\
#                       &= (T_{F} - 32) \times \frac{5}{9} \\
#                       &= \frac{5}{9} T_{F} - 17.7 \\
#            $$
#               #. Note that our final params are $[w,b] = [5.3671, -17.3012]$.
#               #. We need to divide our $w$ by 10 and we get close to $\frac{5}{9}$
#               #. w = 5/9 * 10 = 5.5
#
#
import torch
import numpy as np
import torch.optim as optim
from matplotlib import pyplot as plt
torch.set_printoptions(edgeitems=2, linewidth=75)

# 'Celcius' values
t_c = torch.tensor([0.5, 14.0, 15.0, 28.0, 11.0,
                    8.0, 3.0, -4.0, 6.0, 13.0, 21.0])

# 'Unknown' values
t_u = torch.tensor([35.7, 55.9, 58.2, 81.9, 56.3, 48.9,
                    33.9, 21.8, 48.4, 60.4, 68.4])

# p120 - this is a cheap and easy way to have the values stay close to [-1,1]
#   --> e.g. think regularize / normalize
t_un = 0.1 * t_u

## Define Loss function
def loss_fn(t_p, t_c):
    squared_diffs = (t_p - t_c)**2
    return squared_diffs.mean()





###########
########### ORIGINAL LINEAR MODEL
###########
## Define Model
def model(t_u, w, b):
    return w * t_u + b

#print(f'Now do a training loop with optim.SGD and pseudo-normalized unknown data:')
print(f'\n\nLinear Model : ')
# Now we can abstract away the specific optimization scheme
def training_loop(n_epochs, optimizer, params, t_u, t_c):
    for epoch in range(1, n_epochs + 1):
        t_p = model(t_u, *params)
        loss = loss_fn(t_p, t_c)

        # p129 - Recall we need to reset gradient, this is just how
        #        derivatives accumulate in pytorch
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if epoch % 500 == 0:
            print('    Epoch %d, Loss %f' % (epoch, float(loss)))

    return params

params = torch.tensor([1.0, 0.0], requires_grad=True)
learning_rate = 1e-2
print(f'    params = {params}')
print(f'    learning_rate = {learning_rate}')
print(f'    optimizer = optimizer.SGD')
## IMPORTANT - Crutial that 'params' used to initilize the optimizer is the
##             same as passed below in training loop
optimizer = optim.SGD([params], lr=learning_rate)

training_loop(
    n_epochs = 5000,
    optimizer = optimizer,
    ## IMPORTANT - Crutial this is same 'params' used to initilize the optimizer
    ##             b/c this params is used by the model and loss_fn where the
    ##             gradient gets computed.
    params = params,
    ## use pseudo-normalized unknown data
    t_u = t_un,
    t_c = t_c)


print(f'    params = {params}')
print(f'\n\n')
###########
###########
fig = plt.figure()
gs = fig.add_gridspec(1,2)
ax = fig.add_subplot(gs[0,0])
ax.set_title("Linear Model")
x=np.arange(0,len(t_c), 1)

# Stupid plot
#ax.plot(t_u, t_c, 'o',  color = 'blue', label='known temp (Celcius)')
##ax.plot(x, t_u, '*',  color = 'red', label='unknown temp ')
#y = (model(t_un, *params) ).detach().numpy()
#ax.plot(t_u, y, linestyle = '--', color = 'red', label='linear model fit')

ax.plot(t_u, t_c, '*',  color = 'red')
y = (model(t_un, *params) ).detach().numpy()
ax.plot(t_u, y, linestyle = '--', color = 'blue', label='linear model fit')
ax.set_ylabel("Celcius")
ax.set_xlabel("Unknown")

ax.legend()




###########
########### NON-LINEAR MODEL
###########
## Define Model
def model(t_u, w2, w1, b):
    return w2 * (t_u)**2 + w1 * t_u + b

#print(f'Now do a training loop with optim.SGD and pseudo-normalized unknown data:')
print(f'\n\nNon-Linear Model : ')
# Now we can abstract away the specific optimization scheme
def training_loop(n_epochs, optimizer, params, t_u, t_c):
    for epoch in range(1, n_epochs + 1):
        t_p = model(t_u, *params)
        loss = loss_fn(t_p, t_c)

        # p129 - Recall we need to reset gradient, this is just how
        #        derivatives accumulate in pytorch
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if epoch % 500 == 0:
            print('    Epoch %d, Loss %f' % (epoch, float(loss)))

    return params

params = torch.tensor([1.0, 1.0, 0.0], requires_grad=True)
learning_rate = 1e-4
print(f'    params = {params}')
print(f'    learning_rate = {learning_rate}')
print(f'    optimizer = optimizer.SGD')
## IMPORTANT - Crutial that 'params' used to initilize the optimizer is the
##             same as passed below in training loop
optimizer = optim.SGD([params], lr=learning_rate)

training_loop(
    n_epochs = 5000,
    optimizer = optimizer,
    ## IMPORTANT - Crutial this is same 'params' used to initilize the optimizer
    ##             b/c this params is used by the model and loss_fn where the
    ##             gradient gets computed.
    params = params,
    ## use pseudo-normalized unknown data
    t_u = t_un,
    t_c = t_c)


print(f'    params = {params}')
print(f'\n\n')
###########
###########

ax = fig.add_subplot(gs[0,1])
ax.set_title("Non-Linear Model")
x=np.arange(0,len(t_c), 1)

ax.plot(t_u, t_c, '*',  color = 'red')
#ax.plot(x, t_u, '*',  color = 'red', label='unknown temp ')
#t_un = sorted(t_un)
y = (model(t_un, *params) ).detach().numpy()
# Sort to make plot nicer and so lines aren't crazy
x = t_u.sort().values
idx = t_u.sort().indices
y = y[idx]

ax.plot(x, y, linestyle = '--', color = 'blue', label='non-linear model fit')
ax.set_ylabel("Celcius")
ax.set_xlabel("Unknown")
ax.legend()
fig.show()


#fig = plt.figure()
#gs = fig.add_gridspec(1,1)
#ax = fig.add_subplot(gs[0,0])

