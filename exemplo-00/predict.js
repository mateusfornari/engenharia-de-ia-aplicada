import tf from '@tensorflow/tfjs-node'

async function predict(model, pessoa){
    const tensorPessoa = tf.tensor2d(pessoa);
    const prediction = model.predict(tensorPessoa);
    const predArray = await prediction.array();
    return predArray[0];
}

const pessoa = {nome: "Zé", idade: 28, cor: "verde", localizacao: "Curitiba"};
const tensorPessoaNormalizado = [[0.2, 0, 0, 1, 0, 0, 1]]; // Normalizado com base nos mesmos critérios usados para o treinamento

// Carregando o modelo treinado
const model = await tf.loadLayersModel('file://./modelo-tfjs/model.json');
const prediction = await predict(model, tensorPessoaNormalizado);

const labelsNomes = ["premium", "medium", "basic"];
const predictedLabelIndex = prediction.indexOf(Math.max(...prediction));
console.log(`A categoria da pessoa ${pessoa.nome} é: ${labelsNomes[predictedLabelIndex]}`);