# Cat or elephant?

GPT-6.3 Astra wrote a program that recognises photos. There is no neural net in it, and none was used to train it. On ImageNet it gets 66.0% right, against AlexNet's 56.5%. Jiayi Weng published the program and tells the story in [Beating Neural Nets with Code](https://trinkle23897.github.io/beating-neural-nets/).

What does such a program look at? In 2019 Robert Geirhos and colleagues made 1,280 pictures with [the shape of one thing and the skin of another](https://github.com/rgeirhos/texture-vs-shape): a cat with elephant skin, a bottle made of clocks. People go by the shape. Neural nets of the time mostly went by the skin.

We show the program the same pictures.

![The cat with elephant skin and the five answers: hognose snake, wool, mop, partridge, Egyptian cat](picture.png)

## What happened

The most famous of the pictures is the cat above. The program's five answers, in order: hognose snake, wool, mop, partridge, Egyptian cat. ResNet-50 says African elephant.

| 1,200 pictures | named the shape | named the skin | neither | went by the skin |
|---|---|---|---|---|
| Astra's program | 114 | 648 | 438 | **85%** |
| ResNet-50 | 168 | 564 | 468 | 77% |
| ResNet-18 | 187 | 575 | 438 | 75% |
| AlexNet | 194 | 525 | 481 | 73% |
| People (2019 paper) | | | | 4% |

The last column leaves out the pictures where neither was named, as the paper does.

A program without a neural net has the old weakness of neural nets, and has it worse. Its code suggests why. It cuts the photo into thousands of small patches, compares each one with 992 patterns and adds up the differences. A patch is described by 120 numbers, and only three of them say where it was and how big.

Did we run it right? Weng published the program's answer for each photo in ImageNetV2. We took 150 of those photos, the first by checksum so that nobody picked them. The first answer was the published one 150 times out of 150.

Did we count right? With the counting method of the 2019 paper, which averages the probabilities of all classes that belong to a thing, we get 22.2% shape for ResNet-50. The paper has 22.1%. The paper's AlexNet is another version and went by the shape more often than this one, 43% against 26%.

Every answer is in `results/`. `python look.py count results/*.csv` counts them again.

## At the museum

We also took it to ten famous pictures and let it write the labels. It has to pick one of ImageNet's 1,000 things, and "painting" isn't one of them.

![Six pictures on a museum wall with the program's titles: Cloak, Box turtle, Clog, Dam, Dining table, Golf ball](museum/museum.png)

| picture | first answer | then |
|---|---|---|
| Mona Lisa | cloak | kimono, hoopskirt, tench, jean |
| The Great Wave | clog | pitcher, vase, sandal, goblet |
| Girl with a Pearl Earring | bonnet | bathing cap, bath towel, ice lolly, book jacket |
| The Scream | dam | cowboy boot, radiator, milk can, mosquito net |
| The Starry Night | box turtle | black swan, Border terrier, three-toed sloth, goose |
| The Earth from Apollo 17 | golf ball | chambered nautilus, gong, leatherback turtle, alp |
| Aldrin on the Moon | nail | snail, albatross, guenon, Indian cobra |
| Dogs playing poker | dining table | steel drum, restaurant, caldron, slot |
| American Gothic | military uniform | Windsor tie, suit, bearskin, abaya |
| The Birth of Venus | tray | pitcher, Arabian camel, umbrella, limpkin |

The six on the wall are the ones we liked best. The pictures come from Wikimedia Commons, 960 pixels wide; `museum/museum.py` fetches them and asks again.

## Our guess, written before the first run

The program describes a photo by counting small patches and forgets most of where they were. So it should go by the skin more than AlexNet does: of all the pictures where it names either the shape or the skin, **it picks the shape less than 15% of the time**. In the 2019 paper people picked the shape 96% of the time, AlexNet 43% and ResNet-50 22%.

It came out at 114 of 762, which is 14.96%.

## How

- `look.py` downloads the program at a fixed commit and runs it on a processor instead of a graphics card. That needs 32-bit numbers in place of 16-bit ones and nothing else.
- `look.py check` runs it on ImageNetV2 photos and compares its answers with the ones Weng published for the same files.
- AlexNet, ResNet-18 and ResNet-50 come from torchvision.
- Every model answers with one of 1,000 ImageNet classes. We take its highest class that belongs to one of the 16 things in the pictures, the same way for every model.
- 80 of the 1,280 pictures have the shape and the skin of the same thing. They don't count for the comparison.

## Credits

The program: [Jiayi Weng](https://github.com/Trinkle23897/beating-neural-nets). The pictures and the 16 categories: Geirhos, Rubisch, Michaelis, Bethge, Wichmann and Brendel, [ImageNet-trained CNNs are biased towards texture](https://arxiv.org/abs/1811.12231), CC BY 4.0.
