# See and triage support tickets with embeddings and PCA

A support inbox is a wall of text. Hundreds of tickets come in, and you want to know the shape of the
pile: which messages are about billing, which are technical, which are about shipping, and where a brand
new ticket fits. Reading every message to find that out does not scale.

This sample turns each ticket into numbers, squeezes those numbers down to a 2-D point, and plots the
whole inbox as a scatter chart. Tickets that mean similar things land near each other. Once the groups
are visible, you can drop a new ticket onto the same map and suggest where it belongs.

Everything runs on your machine. A local model makes the numbers, and ML.NET does the math.

## What the program does

1. Embeds 24 labeled support tickets with the local `all-minilm` model through Ollama. Each ticket
   becomes a list of 384 numbers (an embedding).
2. Loads those embeddings into an ML.NET `IDataView`.
3. Runs PCA to project 384 numbers down to 2 so every ticket becomes an `(x, y)` point.
4. Opens the PCA model to explain the result in plain language.
5. Writes a labeled interactive chart (`pca-plot.html`) and a `pca-embeddings.csv`.
6. Routes two held-out tickets to the nearest group as a payoff.

## The concepts, briefly

**Embedding.** A model reads a sentence and returns a fixed list of numbers that captures its meaning.
Sentences with similar meaning get similar numbers. `all-minilm` returns 384 numbers per sentence.

**Why we cannot plot 384 numbers.** A point with 384 coordinates lives in 384 dimensions. We can only
look at 2 or 3. We need a way to flatten the data without losing the structure that matters.

**What PCA does.** Principal Component Analysis finds the directions along which the data spreads out the
most. The first direction (PC1) captures the largest spread, the second (PC2) the next largest, and so on.
Keep the top 2 directions and you get a 2-D map that preserves as much of the original spread as 2 numbers
can hold.

**What the dots mean.** Each dot is a ticket. Dots that sit close together are tickets the model considers
similar in meaning. Clusters are topics.

## Two ML.NET PCA APIs, and why we use both

ML.NET gives you two ways to run PCA, and they expose different things:

- `Transforms.ProjectToPrincipalComponents` is the concise one. You give it a feature column and a rank,
  and it hands back the projected coordinates. It does not expose the components it found. We use it for
  the plotted points and the CSV.
- `AnomalyDetection.Trainers.RandomizedPca` fits a model whose parameters (`PcaModelParameters`) expose
  `GetEigenVectors` and `GetMean` through the public API. We use it to pull the real components and the
  mean, which lets us measure how faithfully the 2-D picture rebuilds the original.

One detail worth knowing: neither API exposes the eigenvalues (the amount of variance along each
direction). We derive that ourselves by measuring the spread of the projected coordinates, which is the
same quantity.

## Prerequisites

- The .NET 10 SDK.
- [Ollama](https://ollama.com) running locally, with the model pulled:

  ```
  ollama serve
  ollama pull all-minilm
  ```

The program checks for the model and prints these commands if it cannot reach Ollama.

## Run it

```
dotnet run pca-embeddings.cs
```

This is a file-based app, so there is no project file to manage. The packages and a couple of build
settings live in directives at the top of `pca-embeddings.cs`. Packages restore from nuget.org only,
enforced by `nuget.config`.

When it finishes you get two files:

- `pca-embeddings.csv` with one row per ticket: `Text,Category,X,Y`.
- `pca-plot.html` with the interactive scatter chart. Open it in a browser.

## How the code is organized

The file reads top to bottom. Each section has a short comment.

1. **Corpus.** 24 tickets, 8 each for billing, technical, and shipping, plus 2 held-out "new" tickets we
   route at the end.
2. **Embeddings.** We surface `OllamaApiClient` as a `Microsoft.Extensions.AI`
   `IEmbeddingGenerator<string, Embedding<float>>` and call `GenerateAsync`. We validate the count and the
   384 dimension before continuing.
3. **Normalize.** We L2-normalize each embedding so PCA reflects the direction of meaning, not the length
   of the vector. The vector math outside the `IDataView` uses `System.Numerics.Tensors` (`TensorPrimitives`).
4. **IDataView.** PCA needs a fixed-size vector column, so we build a `SchemaDefinition` that pins the
   `Features` column to a 384-wide vector. A plain `float[]` would load as a variable-length vector, and
   PCA rejects that.
5. **Project.** `ProjectToPrincipalComponents` with rank 2 gives the plotted coordinates.
6. **Open the box.** `RandomizedPca` gives the components and mean through `PcaModelParameters`.
7. **Interpret.** We print explained variance, reconstruction fidelity, what the axes capture, how well
   the groups separate, and where the new tickets land.
8. **Plot and save.** Plotly.NET draws one colored series per category plus a highlighted marker for the
   new tickets, with the variance percentages in the axis titles.

### About the build directives

File-based apps ship settings tuned for ahead-of-time compilation. Two of those settings get in ML.NET's
way, so we flip them back at the top of the file:

```
#:property JsonSerializerIsReflectionEnabledByDefault=true
#:property PublishAot=false
```

The first lets OllamaSharp serialize its HTTP requests. The second re-enables the dynamic code that
ML.NET uses to read your data into an `IDataView`.

## How to read the output

**Explained variance.** The program prints how much of the original spread each axis keeps, for example
`PC1 14.0%`, `PC2 12.7%`, together `26.7%`. Do not be alarmed that the number is low. Embeddings spread
their meaning across many dimensions, so any 2 of them hold only a slice. What matters for triage is not
the percentage, it is whether the groups separate, and they do.

**Reconstruction fidelity.** We rebuild each ticket from its 2 coordinates and the components, then
measure how much variance the rebuild keeps. It comes out equal to the cumulative explained variance,
which is exactly what PCA theory predicts. That match is a check that the math is sound.

**What the axes capture.** We print the real tickets sitting at each end of PC1 and PC2. Embedding
dimensions have no human-readable names, so this is the honest way to describe an axis: by the messages it
separates.

**Separation.** We print the average distance within a group, the average distance between group centers,
and their ratio. A higher ratio means tighter, better-separated clusters. We also report how often a
ticket's nearest neighbor shares its label.

**Routing.** We embed the held-out tickets, project them onto the same map, and report the nearest group
center. That is the suggestion you would surface to a support agent.

## A note on privacy

Your tickets never leave the machine. The model runs locally through Ollama, and the math runs in process
with ML.NET. The chart references the Plotly rendering library from a CDN when you open it, so the page
needs internet to draw, but none of your ticket text is sent anywhere.
