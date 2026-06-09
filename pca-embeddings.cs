#:package OllamaSharp@5.4.25
#:package Microsoft.Extensions.AI@10.6.0
#:package Microsoft.ML@5.0.0
#:package Plotly.NET@5.1.0
#:package Plotly.NET.CSharp@0.13.0
#:package System.Numerics.Tensors@10.0.8
#:property JsonSerializerIsReflectionEnabledByDefault=true
#:property PublishAot=false

using System.Numerics.Tensors;
using System.Text;
using Microsoft.Extensions.AI;
using Microsoft.ML;
using Microsoft.ML.Data;
using Microsoft.ML.Trainers;
using OllamaSharp;
using PlotlyChart = Plotly.NET.CSharp.Chart;

// ---------------------------------------------------------------------------
// Support ticket triage with embeddings + PCA (ML.NET)
//
// We turn free-text support tickets into embeddings with a local Ollama model,
// then use PCA to squeeze each 384-number embedding down to 2 numbers so we can
// plot every ticket as a dot and see the shape of the inbox.
// ---------------------------------------------------------------------------

const string Endpoint = "http://localhost:11434";
const string ModelName = "all-minilm";
const int Rank = 2;
const int Seed = 42;

// 1. The corpus: short, labeled support tickets, ~8 per category.
var tickets = new List<(string Text, string Category)>
{
    // Billing
    ("I was charged twice for my subscription this month and need a refund.", "billing"),
    ("Why does my invoice show a higher amount than the plan I signed up for?", "billing"),
    ("Please cancel my subscription and stop all future payments.", "billing"),
    ("My credit card was declined but I was still billed, can you check?", "billing"),
    ("I want a refund for the duplicate payment on my account.", "billing"),
    ("Can you explain the extra fee added to my latest bill?", "billing"),
    ("Update the billing address and payment method on my account.", "billing"),
    ("I upgraded my plan but the prorated charge looks wrong.", "billing"),

    // Technical
    ("The app crashes every time I try to open the dashboard.", "technical"),
    ("I can't log in, it keeps saying my password is incorrect.", "technical"),
    ("The export button throws an error and nothing downloads.", "technical"),
    ("Pages load very slowly and sometimes time out completely.", "technical"),
    ("I'm getting a 500 server error when I save my settings.", "technical"),
    ("Two-factor authentication codes never arrive so I'm locked out.", "technical"),
    ("The mobile app freezes on the loading screen after the update.", "technical"),
    ("Search returns no results even though the data exists.", "technical"),

    // Shipping
    ("My package was supposed to arrive last week but tracking hasn't updated.", "shipping"),
    ("The delivery shows as completed but I never received the box.", "shipping"),
    ("Can I change the shipping address before my order ships?", "shipping"),
    ("The item arrived damaged and I need a replacement shipped.", "shipping"),
    ("How long will standard delivery take to reach my city?", "shipping"),
    ("My order is stuck at the carrier facility and isn't moving.", "shipping"),
    ("I need to return a package and print a prepaid shipping label.", "shipping"),
    ("Tracking says delivered but it went to the wrong house.", "shipping"),
};

// Held-out, "unlabeled" tickets we route at the end. The trailing note is the
// true category, kept only so we can sanity-check the routing.
var newTickets = new List<(string Text, string TrueCategory)>
{
    ("I never got the refund you promised for the double charge.", "billing"),
    ("The courier marked my parcel delivered but it's not at my door.", "shipping"),
};

var categories = new[] { "billing", "technical", "shipping" };
var labeledTexts = tickets.Select(t => t.Text).ToList();
var labels = tickets.Select(t => t.Category).ToList();

Console.WriteLine("Support ticket triage with embeddings + PCA (ML.NET)");
Console.WriteLine(new string('=', 60));
Console.WriteLine($"Tickets: {labeledTexts.Count} labeled, {newTickets.Count} held out for routing.");
Console.WriteLine($"Model:   {ModelName} via Ollama at {Endpoint}");
Console.WriteLine();

// 2. Embeddings: ask the local model to turn each ticket into a vector.
using IEmbeddingGenerator<string, Embedding<float>> generator =
    new OllamaApiClient(new Uri(Endpoint), ModelName);

float[][] rawEmbeddings;
float[][] newRawEmbeddings;
try
{
    Console.WriteLine("Generating embeddings...");
    var embeddings = await generator.GenerateAsync(labeledTexts);
    var newEmbeddings = await generator.GenerateAsync(newTickets.Select(t => t.Text).ToList());

    if (embeddings.Count != labeledTexts.Count)
        throw new InvalidOperationException(
            $"Expected {labeledTexts.Count} embeddings but got {embeddings.Count}.");

    rawEmbeddings = embeddings.Select(e => e.Vector.ToArray()).ToArray();
    newRawEmbeddings = newEmbeddings.Select(e => e.Vector.ToArray()).ToArray();
}
catch (Exception ex)
{
    Console.WriteLine();
    Console.WriteLine("Could not reach the embedding model. Is Ollama running?");
    Console.WriteLine("  Start it with:  ollama serve");
    Console.WriteLine($"  Pull the model: ollama pull {ModelName}");
    Console.WriteLine($"Details: {ex.Message}");
    return 1;
}

int dim = rawEmbeddings[0].Length;
if (rawEmbeddings.Any(v => v.Length != dim) || newRawEmbeddings.Any(v => v.Length != dim))
{
    Console.WriteLine("Embedding lengths are not consistent; cannot continue.");
    return 1;
}
Console.WriteLine($"Each embedding has {dim} dimensions.");
Console.WriteLine();

// 3. L2-normalize every embedding so PCA reflects semantic direction, not
//    magnitude. All math outside the IDataView uses System.Numerics.Tensors.
var normalized = rawEmbeddings.Select(L2Normalize).ToArray();
var newNormalized = newRawEmbeddings.Select(L2Normalize).ToArray();

// 4. Build the ML.NET IDataView. PCA needs a FIXED-size vector column, so we
//    fix the Features column type to the runtime embedding dimension.
var mlContext = new MLContext(seed: Seed);

var rows = new List<TicketRow>();
for (int i = 0; i < labeledTexts.Count; i++)
    rows.Add(new TicketRow { Text = labeledTexts[i], Category = labels[i], Features = normalized[i] });

var schemaDef = SchemaDefinition.Create(typeof(TicketRow));
schemaDef[nameof(TicketRow.Features)].ColumnType = new VectorDataViewType(NumberDataViewType.Single, dim);

var dataView = mlContext.Data.LoadFromEnumerable(rows, schemaDef);

// 5. Headline projection: 384-dim -> 2-D with ProjectToPrincipalComponents.
int overSampling = Math.Max(0, Math.Min(rows.Count - Rank - 1, 8));
var pcaPipeline = mlContext.Transforms.ProjectToPrincipalComponents(
    outputColumnName: "PcaFeatures",
    inputColumnName: "Features",
    rank: Rank,
    overSampling: overSampling,
    ensureZeroMean: true,
    seed: Seed);

var pcaModel = pcaPipeline.Fit(dataView);
var projected = pcaModel.Transform(dataView);
var pcaRows = mlContext.Data.CreateEnumerable<PcaRow>(projected, reuseRowObject: false).ToList();

var coords = pcaRows.Select(r => (X: r.PcaFeatures[0], Y: r.PcaFeatures[1])).ToArray();

// 6. Open the box: fit RandomizedPca to pull the real components + mean through
//    the public PcaModelParameters API. The transform hides these; the trainer
//    exposes them, which lets us measure reconstruction fidelity.
var rpcaTrainer = mlContext.AnomalyDetection.Trainers.RandomizedPca(
    featureColumnName: "Features",
    rank: Rank,
    oversampling: overSampling,
    ensureZeroMean: true,
    seed: Seed);

var rpcaModel = rpcaTrainer.Fit(dataView);
PcaModelParameters modelParams = rpcaModel.Model;

VBuffer<float>[] eigenBuffers = null!;
int actualRank;
modelParams.GetEigenVectors(ref eigenBuffers, out actualRank);
VBuffer<float> meanBuffer = default;
modelParams.GetMean(ref meanBuffer);

float[][] eigenVectors = eigenBuffers.Select(v => v.DenseValues().ToArray()).ToArray();
float[] mean = meanBuffer.DenseValues().ToArray();
if (mean.Length == 0) mean = new float[dim]; // no centering edge case
if (eigenVectors.Length < Rank || actualRank < Rank)
{
    Console.WriteLine($"PCA returned only {actualRank} component(s); need {Rank}. Try more or more varied tickets.");
    return 1;
}

// ---------------------------------------------------------------------------
// Interpretation (all vector math via TensorPrimitives)
// ---------------------------------------------------------------------------
Console.WriteLine("Interpreting the result");
Console.WriteLine(new string('-', 60));

// 6a. Explained variance, computed straight from the plotted coordinates.
float totalVariance = 0f;
foreach (var x in normalized)
{
    float d = TensorPrimitives.Distance(x, mean);
    totalVariance += d * d;
}
totalVariance /= normalized.Length;

float varPc1 = ColumnVariance(coords.Select(c => c.X).ToArray());
float varPc2 = ColumnVariance(coords.Select(c => c.Y).ToArray());
float ratio1 = varPc1 / totalVariance;
float ratio2 = varPc2 / totalVariance;

Console.WriteLine("Explained variance (how much of the original spread the 2-D map keeps):");
Console.WriteLine($"  PC1: {ratio1 * 100,5:F1}%");
Console.WriteLine($"  PC2: {ratio2 * 100,5:F1}%");
Console.WriteLine($"  Together: {(ratio1 + ratio2) * 100,5:F1}%");
Console.WriteLine();

// 6b. Reconstruction fidelity, only possible with the real components.
float sumResidual = 0f, sumTotal = 0f;
var centered = new float[dim];
var recon = new float[dim];
var term = new float[dim];
foreach (var x in normalized)
{
    TensorPrimitives.Subtract(x, mean, centered);
    mean.CopyTo(recon, 0);
    for (int k = 0; k < eigenVectors.Length; k++)
    {
        float proj = TensorPrimitives.Dot(eigenVectors[k], centered);
        TensorPrimitives.Multiply(eigenVectors[k], proj, term);
        TensorPrimitives.Add(recon, term, recon);
    }
    float res = TensorPrimitives.Distance(x, recon);
    float tot = TensorPrimitives.Distance(x, mean);
    sumResidual += res * res;
    sumTotal += tot * tot;
}
float retained = sumTotal > 0 ? 1f - sumResidual / sumTotal : 0f;
Console.WriteLine($"Reconstruction fidelity (variance kept after rebuilding from 2 components): {retained * 100,5:F1}%");

// Cross-check: variance along the trainer's own components should match PC1/PC2.
float[] projTrainer1 = normalized.Select(x =>
{
    TensorPrimitives.Subtract(x, mean, centered);
    return TensorPrimitives.Dot(eigenVectors[0], centered);
}).ToArray();
float[] projTrainer2 = normalized.Select(x =>
{
    TensorPrimitives.Subtract(x, mean, centered);
    return TensorPrimitives.Dot(eigenVectors[1], centered);
}).ToArray();
float check1 = ColumnVariance(projTrainer1) / totalVariance;
float check2 = ColumnVariance(projTrainer2) / totalVariance;
Console.WriteLine($"Cross-check via public components: PC1 {check1 * 100:F1}%, PC2 {check2 * 100:F1}% (should track the numbers above).");
// The 2-D subspace total is the order- and sign-invariant quantity; warn if the
// two independent PCA fits disagree on how much variance the plane captures.
float planeTransform = ratio1 + ratio2;
float planeComponents = check1 + check2;
if (Math.Abs(planeTransform - planeComponents) > 0.02f)
    Console.WriteLine($"  Note: the two PCA fits disagree on the captured plane ({planeTransform * 100:F1}% vs {planeComponents * 100:F1}%); treat axis-level numbers with care.");
Console.WriteLine();

// 6c. What do the axes mean? Show the tickets at each extreme.
int lowX = ArgExtreme(coords.Select(c => c.X).ToArray(), min: true);
int highX = ArgExtreme(coords.Select(c => c.X).ToArray(), min: false);
int lowY = ArgExtreme(coords.Select(c => c.Y).ToArray(), min: true);
int highY = ArgExtreme(coords.Select(c => c.Y).ToArray(), min: false);
Console.WriteLine("What the axes capture (tickets at each end):");
Console.WriteLine($"  PC1 low : \"{labeledTexts[lowX]}\"");
Console.WriteLine($"  PC1 high: \"{labeledTexts[highX]}\"");
Console.WriteLine($"  PC2 low : \"{labeledTexts[lowY]}\"");
Console.WriteLine($"  PC2 high: \"{labeledTexts[highY]}\"");
Console.WriteLine();

// 6d. Did the structure survive? Centroids + separation + neighbor agreement.
var centroids = new Dictionary<string, (float X, float Y)>();
foreach (var cat in categories)
{
    var pts = coords.Where((_, i) => labels[i] == cat).ToArray();
    centroids[cat] = (pts.Average(p => p.X), pts.Average(p => p.Y));
}

float intra = 0f; int intraN = 0;
for (int i = 0; i < coords.Length; i++)
{
    var c = centroids[labels[i]];
    intra += Dist2D(coords[i], c);
    intraN++;
}
intra /= intraN;

float inter = 0f; int interN = 0;
for (int a = 0; a < categories.Length; a++)
    for (int b = a + 1; b < categories.Length; b++)
    {
        inter += Dist2D(centroids[categories[a]], centroids[categories[b]]);
        interN++;
    }
inter /= interN;

int sameNeighbor = 0;
for (int i = 0; i < coords.Length; i++)
{
    int best = -1; float bestDist = float.MaxValue;
    for (int j = 0; j < coords.Length; j++)
    {
        if (i == j) continue;
        float d = Dist2D(coords[i], coords[j]);
        if (d < bestDist) { bestDist = d; best = j; }
    }
    if (best >= 0 && labels[best] == labels[i]) sameNeighbor++;
}
Console.WriteLine("Did the categories stay separated in 2-D?");
Console.WriteLine($"  Average distance within a category : {intra:F3}");
Console.WriteLine($"  Average distance between centroids : {inter:F3}");
Console.WriteLine($"  Separation ratio (higher is better): {inter / intra:F2}");
Console.WriteLine($"  Nearest neighbor shares the label  : {sameNeighbor}/{coords.Length} ({100.0 * sameNeighbor / coords.Length:F0}%)");
Console.WriteLine();

// 6e. Route the held-out tickets. Project them with the same transform so they
//     land in the same coordinate system as the plot, then pick the nearest
//     category centroid.
var newRows = new List<TicketRow>();
for (int i = 0; i < newTickets.Count; i++)
    newRows.Add(new TicketRow { Text = newTickets[i].Text, Category = "unknown", Features = newNormalized[i] });

var newView = mlContext.Data.LoadFromEnumerable(newRows, schemaDef);
var newProjected = pcaModel.Transform(newView);
var newPca = mlContext.Data.CreateEnumerable<PcaRow>(newProjected, reuseRowObject: false).ToList();
var newCoords = newPca.Select(r => (X: r.PcaFeatures[0], Y: r.PcaFeatures[1])).ToArray();

Console.WriteLine("Routing the held-out tickets:");
for (int i = 0; i < newTickets.Count; i++)
{
    string predicted = categories
        .OrderBy(cat => Dist2D(newCoords[i], centroids[cat]))
        .First();
    string ok = predicted == newTickets[i].TrueCategory ? "matches" : "differs from";
    Console.WriteLine($"  \"{newTickets[i].Text}\"");
    Console.WriteLine($"     -> {predicted}  ({ok} the expected '{newTickets[i].TrueCategory}')");
}
Console.WriteLine();

// 7. Write the CSV.
var csv = new StringBuilder();
csv.AppendLine("Text,Category,X,Y");
for (int i = 0; i < coords.Length; i++)
    csv.AppendLine($"{CsvEscape(labeledTexts[i])},{labels[i]},{coords[i].X.ToString(System.Globalization.CultureInfo.InvariantCulture)},{coords[i].Y.ToString(System.Globalization.CultureInfo.InvariantCulture)}");
File.WriteAllText("pca-embeddings.csv", csv.ToString());
Console.WriteLine("Wrote pca-embeddings.csv");

// 8. Plot with Plotly.NET and save interactive HTML.
var colors = new Dictionary<string, string>
{
    ["billing"] = "#1f77b4",
    ["technical"] = "#ff7f0e",
    ["shipping"] = "#2ca02c",
};

var charts = new List<Plotly.NET.GenericChart>();
foreach (var cat in categories)
{
    var idx = Enumerable.Range(0, coords.Length).Where(i => labels[i] == cat).ToArray();
    // Concrete arrays: a user-defined conversion cannot start from an interface
    // type, so MultiText must be a string[], not an IEnumerable<string>.
    double[] xs = idx.Select(i => (double)coords[i].X).ToArray();
    double[] ys = idx.Select(i => (double)coords[i].Y).ToArray();
    string[] hover = idx.Select(i => labeledTexts[i]).ToArray();
    charts.Add(PlotlyChart.Point<double, double, string>(
        x: xs,
        y: ys,
        Name: cat,
        MultiText: hover,
        MarkerColor: Plotly.NET.Color.fromString(colors[cat])
    ));
}

double[] newXs = newCoords.Select(c => (double)c.X).ToArray();
double[] newYs = newCoords.Select(c => (double)c.Y).ToArray();
string[] newHover = newTickets.Select(t => t.Text).ToArray();
charts.Add(PlotlyChart.Point<double, double, string>(
    x: newXs,
    y: newYs,
    Name: "new ticket",
    MultiText: newHover,
    MarkerColor: Plotly.NET.Color.fromString("#d62728"),
    MarkerSymbol: Plotly.NET.StyleParam.MarkerSymbol.Star
));

var combined = PlotlyChart.Combine(charts);
combined = Plotly.NET.CSharp.GenericChartExtensions.WithXAxisStyle<double, double, string>(
    combined, TitleText: $"PC1 ({ratio1 * 100:F1}% of variance)");
combined = Plotly.NET.CSharp.GenericChartExtensions.WithYAxisStyle<double, double, string>(
    combined, TitleText: $"PC2 ({ratio2 * 100:F1}% of variance)");
combined = Plotly.NET.GenericChartExtensions.WithTitle(
    combined, "Support tickets in 2-D (all-minilm embeddings -> PCA)", null);

Plotly.NET.CSharp.GenericChartExtensions.SaveHtml(combined, "pca-plot.html");
Console.WriteLine("Wrote pca-plot.html");
Console.WriteLine();
Console.WriteLine("Done. Open pca-plot.html to explore the map.");
return 0;

// ---------------------------------------------------------------------------
// Helpers (vector math via System.Numerics.Tensors)
// ---------------------------------------------------------------------------
static float[] L2Normalize(float[] v)
{
    float norm = TensorPrimitives.Norm(v);
    if (norm < 1e-8f) return (float[])v.Clone();
    var outv = new float[v.Length];
    TensorPrimitives.Multiply(v, 1f / norm, outv);
    return outv;
}

static float ColumnVariance(float[] column)
{
    float sum = TensorPrimitives.Sum(column);
    float meanVal = sum / column.Length;
    var centeredCol = new float[column.Length];
    TensorPrimitives.Subtract(column, meanVal, centeredCol);
    return TensorPrimitives.SumOfSquares(centeredCol) / column.Length;
}

static int ArgExtreme(float[] values, bool min)
{
    int idx = 0;
    for (int i = 1; i < values.Length; i++)
    {
        if (min && values[i] < values[idx]) idx = i;
        if (!min && values[i] > values[idx]) idx = i;
    }
    return idx;
}

static float Dist2D((float X, float Y) a, (float X, float Y) b)
{
    float dx = a.X - b.X, dy = a.Y - b.Y;
    return MathF.Sqrt(dx * dx + dy * dy);
}

static string CsvEscape(string s) => "\"" + s.Replace("\"", "\"\"") + "\"";

// ---------------------------------------------------------------------------
// POCOs for ML.NET materialization (classes with public get/set, not records).
// ---------------------------------------------------------------------------
class TicketRow
{
    public string Text { get; set; } = "";
    public string Category { get; set; } = "";
    public float[] Features { get; set; } = Array.Empty<float>();
}

class PcaRow
{
    public string Text { get; set; } = "";
    public string Category { get; set; } = "";

    [VectorType(2)]
    public float[] PcaFeatures { get; set; } = Array.Empty<float>();
}
