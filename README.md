# Neural Network from Scratch 🧠

Ek chhota sa neural network jo **sirf NumPy** se bana hai (koi PyTorch/TensorFlow nahi), aur saath mein ek **live visual page** jahan network aap ki aankhon ke saamne seekhta hai.

![Live training](screenshots/live-training.png)

## Is repo mein kya hai?

| File | Kya karti hai |
|------|---------------|
| `neural_network.py` | Python mein neural network. Har line par Roman Urdu/English comments. |
| `index.html` | Browser mein chalne wala interactive visual. Network live train hota hai. |
| `requirements.txt` | Python ki zaroori library (sirf `numpy`). |

## Kaise chalayein

### 1. Python wala network

```bash
pip install -r requirements.txt
python neural_network.py
```

Ye do cheezein seekhega:
- **XOR**: ek purana puzzle jo seedhi line se hal nahi hota. Network 100% sahi seekh leta hai.
- **Circle**: point circle ke andar hai ya bahar. Test data par ~97% accuracy, aur terminal mein ek chhota sa map bhi banata hai.

### 2. Visual page

Bas `index.html` ko double-click karke browser mein khol dein. Kuch install karne ki zaroorat nahi.

- **Lines** = weights. Moti line = mazboot connection. Safed = positive, orange = negative.
- **Cyan numbers** = har neuron ki activation (wo kitna "on" hai).
- **Node par mouse** le jayein to us ka bias aur weights nazar aayenge.
- Right side par **dataset badlein** (Circle, XOR, Spiral), learning rate aur neurons ki tadaad change karein.

## Neural network asal mein hai kya? (simple zubaan mein)

Socho ek bachcha billi pehchanna seekh raha hai. Pehle wo ghalti karta hai, aap batate ho "nahi, ye kutta hai", aur wo apni soch thodi si badal leta hai. Neural network bhi yahi karta hai:

1. **Forward pass**: input (jaise `x1, x2`) layers se guzarta hai. Har neuron apne inputs ko weights se multiply karke jodta hai, phir activation function lagata hai.
2. **Loss**: network ka jawab asal jawab se kitna door hai? Is "ghalti" ko ek number mein naapte hain.
3. **Backpropagation**: ghalti ko peeche ki taraf bhejte hain taake har weight ko pata chale ke ghalti mein us ka kitna hissa tha.
4. **Gradient descent**: har weight ko thoda sa us taraf badalte hain jahan ghalti kam ho.
5. Ye chaar steps **hazaaron baar** dohrao: network seekh jata hai.

```
input  --->  hidden layer(s)  --->  output
(x1,x2)      (tanh neurons)         (0..1 probability)
```

## Aage kya seekhein?

- `neural_network.py` mein `n_hidden` ya `learning_rate` badal kar dekhein kya hota hai.
- Visual page par learning rate 1.0 kar dein, phir 0.01. Farq dekhein.
- Agla qadam: handwritten digits (MNIST) pehchanna, ya PyTorch seekhna.
