import torch
import torch.nn as nn

class Vanilla_SGD:
    def __init__(self, parameters, learning_rate=0.001 ):
        self.learning_rate = learning_rate
        self.parameters = list(parameters)
        # because the model.parameters() return iterator that gets exhausted when iterated over.

    def zero_grad(self):
        for i in self.parameters:
            i.grad = None
    
    def step(self):
        with torch.no_grad():
            for i in self.parameters:
                if i.grad is not None:
                    i -= self.learning_rate * i.grad
                # else:
                    # i += self.learning_rate * i.grad
                # this above is wrong, if a param has no gradient then we skip its update
                # as it has no gradient info to use.
                
                
                
if __name__ == "__main__":
    w = torch.nn.Parameter(torch.tensor([5.0]))

    optimizer = Vanilla_SGD([w], learning_rate=0.1)

    # Simulate a gradient
    w.grad = torch.tensor([10.0])

    print("Gradient before clearing:", w.grad)
    print("Before:", w.item())

    optimizer.step()

    print("After:", w.item())

    optimizer.zero_grad()
    print("Gradient after clearing:", w.grad)
    
