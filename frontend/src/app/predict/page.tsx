
"use client";

import { useState } from "react";
import { Card, CardContent, CardHeader, CardTitle, CardDescription, CardFooter } from "@/components/ui/card";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { Select, SelectContent, SelectItem, SelectTrigger, SelectValue } from "@/components/ui/select";
import { Button } from "@/components/ui/button";
import { PredictionBadge } from "@/components/dashboard/prediction-badge";
import { MachineType, Prediction } from "@/lib/types";
import { runManualPrediction } from "@/lib/api";
export default function ManualPredictPage() {
  const [result, setResult] = useState<Prediction | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [isLoading, setIsLoading] = useState(false);

  const handlePredict = async (e: React.FormEvent<HTMLFormElement>) => {
    e.preventDefault();
    setIsLoading(true);
    setError(null);
    const formData = new FormData(e.currentTarget);

    try {
      const response = await runManualPrediction({
        machine_type: formData.get('type') as MachineType,
        air_temp_k: Number(formData.get('air')),
        process_temp_k: Number(formData.get('proc')),
        rpm: Number(formData.get('rpm')),
        torque_nm: Number(formData.get('torque')),
        tool_wear_min: Number(formData.get('wear')),
        source: 'manual',
      });
      if (!response) throw new Error('Prediction failed');
      setResult(response.prediction);
    } catch {
      // Never show a made-up prediction: an unreachable API is reported as an error.
      setResult(null);
      setError(
        'Could not get a prediction from the API. Check that the backend is running and that ' +
          'NEXT_PUBLIC_API_URL and the backend CORS_ORIGINS are configured.'
      );
    } finally {
      setIsLoading(false);
    }
  };

  return (
    <div className="max-w-4xl mx-auto space-y-6">
      <div>
        <h1 className="text-3xl font-bold tracking-tight">Manual Prediction</h1>
        <p className="text-muted-foreground">Test the model with custom sensor values (Bypasses IoT Poller).</p>
      </div>

      <div className="grid gap-6 lg:grid-cols-3">
        <Card className="lg:col-span-2">
          <form onSubmit={handlePredict}>
            <CardHeader>
              <CardTitle>Input Parameters</CardTitle>
              <CardDescription>All 6 model features are required for honest prediction.</CardDescription>
            </CardHeader>
            <CardContent className="grid gap-4 sm:grid-cols-2">
              <div className="space-y-2">
                <Label htmlFor="type">Machine Type</Label>
                <Select name="type" defaultValue="M">
                  <SelectTrigger id="type">
                    <SelectValue />
                  </SelectTrigger>
                  <SelectContent>
                    <SelectItem value="L">Low (L)</SelectItem>
                    <SelectItem value="M">Medium (M)</SelectItem>
                    <SelectItem value="H">High (H)</SelectItem>
                  </SelectContent>
                </Select>
              </div>
              <div className="space-y-2">
                <Label htmlFor="air">Air Temp [K]</Label>
                <Input id="air" name="air" type="number" step="0.1" defaultValue="300" required />
              </div>
              <div className="space-y-2">
                <Label htmlFor="proc">Process Temp [K]</Label>
                <Input id="proc" name="proc" type="number" step="0.1" defaultValue="310" required />
              </div>
              <div className="space-y-2">
                <Label htmlFor="rpm">Rotational Speed [RPM]</Label>
                <Input id="rpm" name="rpm" type="number" defaultValue="1500" required />
              </div>
              <div className="space-y-2">
                <Label htmlFor="torque">Torque [Nm]</Label>
                <Input id="torque" name="torque" type="number" step="0.1" defaultValue="40" required />
              </div>
              <div className="space-y-2">
                <Label htmlFor="wear">Tool Wear [min]</Label>
                <Input id="wear" name="wear" type="number" defaultValue="0" required />
              </div>
            </CardContent>
            <CardFooter>
              <Button type="submit" className="w-full" disabled={isLoading}>
                {isLoading ? "Running Inference..." : "Run ML Model"}
              </Button>
            </CardFooter>
          </form>
        </Card>

        <Card className="h-fit">
          <CardHeader>
            <CardTitle>Result</CardTitle>
          </CardHeader>
          <CardContent className="flex flex-col items-center justify-center min-h-[200px] text-center">
            {error ? (
              <div role="alert" className="text-sm text-destructive">{error}</div>
            ) : result ? (
              <PredictionBadge
                type={result.failureType}
                confidence={result.confidence}
                failureProbability={result.failureProbability}
                alert={result.alert}
                toolWearAdvisory={result.toolWearAdvisory}
                className="w-full"
              />
            ) : (
              <div className="text-muted-foreground italic">
                Enter parameters and run the model to see result.
              </div>
            )}
          </CardContent>
        </Card>
      </div>
    </div>
  );
}
