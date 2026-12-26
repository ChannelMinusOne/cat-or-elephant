# Cat or elephant?

GPT-6.3 Astra wrote a program that recognises photos. There is no neural net in it, and none was used to train it. On ImageNet it gets 66.0% right, against AlexNet's 56.5%. Jiayi Weng published the program and tells the story in [Beating Neural Nets with Code](https://trinkle23897.github.io/beating-neural-nets/).

What does such a program look at? In 2019 Robert Geirhos and colleagues made 1,280 pictures with [the shape of one thing and the skin of another](https://github.com/rgeirhos/texture-vs-shape): a cat with elephant skin, a bottle made of clocks. People go by the shape. Neural nets of the time mostly went by the skin.

We show the program the same pictures.

## Our guess, written before the first run

The program describes a photo by counting small patches and forgets most of where they were. So it should go by the skin more than AlexNet does: of all the pictures where it names either the shape or the skin, **it picks the shape less than 15% of the time**. In the 2019 paper people picked the shape 96% of the time, AlexNet 43% and ResNet-50 22%.

## How

- `look.py` downloads the program at a fixed commit and runs it on a processor instead of a graphics card. That needs 32-bit numbers in place of 16-bit ones and nothing else.
- `--check` runs it on ImageNetV2 photos and compares its answers with the ones Weng published for the same files.
- AlexNet, ResNet-18 and ResNet-50 come from torchvision.
- Every model answers with one of 1,000 ImageNet classes. We take its highest class that belongs to one of the 16 things in the pictures, the same way for every model.
- 80 of the 1,280 pictures have the shape and the skin of the same thing. They don't count for the comparison.

## Credits

The program: [Jiayi Weng](https://github.com/Trinkle23897/beating-neural-nets). The pictures and the 16 categories: Geirhos, Rubisch, Michaelis, Bethge, Wichmann and Brendel, [ImageNet-trained CNNs are biased towards texture](https://arxiv.org/abs/1811.12231), CC BY 4.0.
