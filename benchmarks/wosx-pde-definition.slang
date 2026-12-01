module wosx_pde_definition;
import wosx;

public struct BenchmarkPDE : IPDE<DataType, 2>
{
    public typedef HarmonicGreensFnFreeSpace2D GreensFnFreeSpace;
    public typedef HarmonicGreensFnBall2D GreensFnBall;
    public float mSplitRadius;
    public DataType source(float2 x) { return DataType(0.0); }
    public DataType dirichlet(float2 x, bool aligned = false)
    { return DataType(length(x) > mSplitRadius ? 1.0 : 0.0); }
    public DataType robin(float2 x, float2 n, bool aligned = false) { return DataType(0.0); }
    public float robinCoeff(float2 x, float2 n, bool aligned = false) { return 0.0; }
    public float absorptionCoeff() { return 0.0; }
    public bool isSourceConstant() { return true; }
    public bool areRobinConditionsPureNeumann() { return true; }
    public bool areRobinCoeffsNonnegative() { return true; }
};
public typedef BenchmarkPDE PDEType;
