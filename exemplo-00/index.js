import tf, { train } from '@tensorflow/tfjs-node'

async function trainModel(xs, ys) {
    const model = tf.sequential();

    // Adicionamos uma camada densa com 7 neurônios (uma para cada feature) e função de ativação ReLU
    model.add(tf.layers.dense({ inputShape: [7], units: 80, activation: 'relu' }));
    // Adicionamos uma camada de saída com 3 neurônios (uma para cada categoria) e função de ativação softmax
    model.add(tf.layers.dense({ units: 3, activation: 'softmax' }));
    
    // Compilamos o modelo com otimizador Adam e função de perda categoricalCrossentropy
    model.compile({
        optimizer: 'adam',
        loss: 'categoricalCrossentropy',
        metrics: ['accuracy']
    });
    await model.fit(xs, ys, {
        verbose: 0,
        epochs: 100,
        shuffle: true,
        callbacks: {
            onEpochEnd: (epoch, logs) => {
                console.log(`Epoch ${epoch + 1}: loss = ${logs.loss.toFixed(4)}, accuracy = ${logs.acc.toFixed(4)}`);
            }
        }
    });
    return model;
}

async function predict(model, pessoa){
    const tensorPessoa = tf.tensor2d(tensorPessoaNormalizado);
    const prediction = model.predict(tensorPessoa);
    const predArray = await prediction.array();
    console.log(predArray);
}

const tensorPessoasNormalizado = [
    [0.33, 1, 0, 0, 1, 0, 0], // Erick
    [0, 0, 1, 0, 0, 1, 0],    // Ana
    [1, 0, 0, 1, 0, 0, 1]     // Carlos
]

// Labels das categorias a serem previstas (one-hot encoded)
// [premium, medium, basic]
const labelsNomes = ["premium", "medium", "basic"]; // Ordem dos labels
const tensorLabels = [
    [1, 0, 0], // premium - Erick
    [0, 1, 0], // medium - Ana
    [0, 0, 1]  // basic - Carlos
];

// Criamos tensores de entrada (xs) e saída (ys) para treinar o modelo
const inputXs = tf.tensor2d(tensorPessoasNormalizado)
const outputYs = tf.tensor2d(tensorLabels)

const model = await trainModel(inputXs, outputYs);

const pessoa = {nome: "Zé", idade: 28, cor: "verde", localizacao: "Curitiba"};
const tensorPessoaNormalizado = [[0.2, 0, 0, 1, 0, 0, 1]]; // Normalizado com base nos mesmos critérios usados para o treinamento

await predict(model, tensorPessoaNormalizado);