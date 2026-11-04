# Purpose :
#   Here we have two thermometers, one in known values (in Celcius) and the other
#   in unknown units.  It is important to note that the data t_c and t_u
#   are collected at the same points in time.
#
#   So basically, this model is providing the slope and offset of the 'unknown'
#   values.
#
#   Output of this code converges to : params = tensor([  5.3671, -17.3012])
#       Equation for converting Fareinheit to Celcius is
#        $$
#           T_{C}   &= (T_{F} - 32) \times \frac{5}{9} \\
#                   &= (T_{F} - 32) \times \frac{5}{9} \\
#                   &= \frac{5}{9} T_{F} - 17.7 \\
#        $$
#           #. Note that our final params are $[w,b] = [5.3671, -17.3012]$.
#           #. We need to divide our $w$ by 10 and we get close to $\frac{5}{9}$
#           #. w = 5/9 * 10 = 5.5
#
#
import torch
import numpy as np
import torch.optim as optim
import torch.nn as nn
from matplotlib import pyplot as plt
from collections import OrderedDict

torch.set_printoptions(edgeitems=2, linewidth=75)
# 'Celcius' values
t_c = [0.5,  14.0, 15.0, 28.0, 11.0,  8.0,  3.0, -4.0,  6.0, 13.0, 21.0]
# 'Unknown' values
t_u = [35.7, 55.9, 58.2, 81.9, 56.3, 48.9, 33.9, 21.8, 48.4, 60.4, 68.4]

# Convert to torch tensor, 'unsqueeze' makes it like a column vector
# --> Q : is that the proper way to think of this?
# --> A : maybe? It is like adding an 'extra' dimension at axis 1
t_c = torch.tensor(t_c).unsqueeze(1)
t_u = torch.tensor(t_u).unsqueeze(1)

##########
##### Machinery for splitting into training and validation set #####
##########
n_samples = t_u.shape[0]
n_val = int(0.2 * n_samples)

shuffled_indices = torch.randperm(n_samples)

train_indices = shuffled_indices[:-n_val]
val_indices = shuffled_indices[-n_val:]

train_indices, val_indices
# Training data
t_u_train = t_u[train_indices]
t_c_train = t_c[train_indices]

# Validation data
t_u_val = t_u[val_indices]
t_c_val = t_c[val_indices]

# p120 - this is a cheap and easy way to have the values stay close to [-1,1]
#   --> e.g. think regularize / normalize
t_un_train = 0.1 * t_u_train
t_un_val = 0.1 * t_u_val
##########
##########


##################################################
#### Section : 6.2.1 - Now try using torch.nn ####
##################################################

# Only real change is that we aren't explicitly passing `params` to model()
def training_loop(n_epochs, optimizer, model, loss_fn, t_u_train, t_u_val,
                  t_c_train, t_c_val):
    for epoch in range(1, n_epochs + 1):
        # Now model is passed in, instead of the individual params
        t_p_train = model(t_u_train)
        loss_train = loss_fn(t_p_train, t_c_train)
        t_p_val = model(t_u_val)

        loss_val = loss_fn(t_p_val, t_c_val)

        optimizer.zero_grad()
        loss_train.backward() # <2>
        optimizer.step()

        if epoch == 1 or epoch % 1000 == 0:
            print(f"    Epoch {epoch}, Training loss {loss_train.item():.4f},"
                  f" Validation loss {loss_val.item():.4f}")
#def loss_fn(t_p, t_c):
#    squared_diffs = (t_p - t_c)**2
#    return squared_diffs.mean()



# Exercises here!


#### This is
neuron_count = 8
print(f'\n\nseq_model w/ {neuron_count} neurons:')

seq_model = nn.Sequential(OrderedDict([
    ('hidden_linear', nn.Linear(1, neuron_count)),
    ('hidden_activation', nn.Tanh()),
    ('output_linear', nn.Linear(neuron_count, 1))
]))

optimizer = optim.SGD(seq_model.parameters(), lr=1e-3)

training_loop(
    n_epochs = 5000,
    optimizer = optimizer,
    model = seq_model,
    loss_fn = nn.MSELoss(),
    t_u_train = t_un_train,
    t_u_val = t_un_val,
    t_c_train = t_c_train,
    t_c_val = t_c_val)

t_range = torch.arange(20., 90.).unsqueeze(1)

fig = plt.figure()
plt.xlabel("Fahrenheit")
plt.ylabel("Celsius")
plt.plot(t_u.numpy(), t_c.numpy(), 'o')
plt.plot(t_range.numpy(), seq_model(0.1 * t_range).detach().numpy(), 'c-')
plt.plot(t_u.numpy(), seq_model(0.1 * t_u).detach().numpy(), 'kx')
plt.show()
