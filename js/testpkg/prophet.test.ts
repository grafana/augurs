import { readFileSync } from "node:fs";
import {
  Prophet,
  ProphetHoliday,
  ProphetHolidayOccurrence,
  ProphetRegressor,
  ProphetSeasonality,
  ProphetSeasonalityOption,
  initSync
} from '@bsull/augurs/prophet';
import { optimizer } from '@bsull/augurs-prophet-wasmstan';
import { describe, expect, it } from 'vitest';

initSync({ module: readFileSync('node_modules/@bsull/augurs/prophet_bg.wasm') });

const START_TIMESTAMP = 1704067200;
const NINE_DAYS = 9 * 86400;
const TOTAL_LENGTH = 24;
const ds = Array.from({ length: TOTAL_LENGTH }, (_, i) => START_TIMESTAMP + (i * NINE_DAYS));
const y = Array.from({ length: TOTAL_LENGTH }, (_, i) => i + 1); // [1, 2, ..., 24]
const cap = Array(y.length).fill(24.0);
const floor = Array(y.length).fill(0.0);

describe('Prophet', () => {
  it('can be instantiated', () => {
    const prophet = new Prophet({ optimizer });
    expect(prophet).toBeInstanceOf(Prophet);
  });

  it('uses the native optimizer by default', () => {
    const native = new Prophet();
    native.fit({ ds, y });
    const wasmstan = new Prophet({ optimizer });
    wasmstan.fit({ ds, y });
    const expected = wasmstan.predict().yhat.point;
    native.predict().yhat.point.forEach((p, i) => expect(p).toBeCloseTo(expected[i], 1));
  });

  it('can be fit to a constant series', () => {
    const prophet = new Prophet();
    prophet.fit({ ds, y: Array(ds.length).fill(0) });
    const preds = prophet.predict();
    preds.yhat.point.forEach((p) => expect(p).toBeCloseTo(0));
  });

  it('can be fit with arrays', () => {
    const prophet = new Prophet({ optimizer });
    prophet.fit({ ds, y });
    const preds = prophet.predict();
    expect(preds.yhat.point).toHaveLength(y.length);
  });

  it('can be fit with typed arrays', () => {
    const prophet = new Prophet({ optimizer });
    prophet.fit({ ds: new BigInt64Array(ds.map(BigInt)), y: new Float64Array(y) });
    const preds = prophet.predict();
    expect(preds.yhat.point).toHaveLength(y.length);
  });

  it('accepts cap/floor', () => {
    const prophet = new Prophet({ optimizer });
    prophet.fit({ ds, y, cap, floor });
    const preds = prophet.predict();
    expect(preds.yhat.point).toHaveLength(y.length);
  });

  it('places changepoints inside changepointWindow', () => {
    const windowed = new Prophet({ changepointWindow: [ds[0], ds[11]] });
    windowed.fit({ ds, y });
    expect(windowed.predict().yhat.point).toHaveLength(y.length);
    const outside = new Prophet({ changepointWindow: [ds[23] + 1, ds[23] + 2] });
    expect(() => outside.fit({ ds, y })).toThrow(/overlap the training data/);
  });

  it('returns regular arrays', () => {
    const prophet = new Prophet({ optimizer });
    prophet.fit({ ds, y });
    const preds = prophet.predict();
    expect(preds.yhat.point).toHaveLength(y.length);
    expect(preds.yhat.point).toBeInstanceOf(Array);
  });

  it('samples with MCMC', () => {
    const n = 120;
    const dailyDs = Array.from({ length: n }, (_, i) => START_TIMESTAMP + i * 86400);
    const dailyY = dailyDs.map((_, i) => 10 + 0.05 * i + Math.sin((2 * Math.PI * i) / 7) + 0.1 * Math.cos(i * 1.7));
    const map = new Prophet({ intervalWidth: 0.8 });
    map.fit({ ds: dailyDs, y: dailyY });
    const mcmc = new Prophet({ intervalWidth: 0.8, mcmcSamples: 100 });
    mcmc.fit({ ds: dailyDs, y: dailyY });
    const expected = map.predict().yhat.point;
    const preds = mcmc.predict();
    preds.yhat.point.forEach((p, i) => expect(Math.abs(p - expected[i])).toBeLessThan(0.5));
    // Unlike the optimized model's, the seasonalities' intervals have width.
    const weekly = preds.seasonalities.get('weekly')!.intervals!;
    weekly.upper.forEach((u, i) => expect(u).toBeGreaterThan(weekly.lower[i]));
  });

  it('takes sampling options with MCMC', () => {
    const n = 120;
    const dailyDs = Array.from({ length: n }, (_, i) => START_TIMESTAMP + i * 86400);
    const dailyY = dailyDs.map((_, i) => 10 + 0.05 * i + Math.sin((2 * Math.PI * i) / 7));
    const fit = (opts: object) => {
      const model = new Prophet({ mcmcSamples: 100 });
      model.fit({ ds: dailyDs, y: dailyY }, opts);
      return model.predict().yhat.point;
    };
    // A seed makes the draws, and so the point forecast, reproducible.
    const a = fit({ seed: 1, chains: 2, rescueChains: false, disperseStarts: false });
    expect(fit({ seed: 1, chains: 2, rescueChains: false, disperseStarts: false })).toEqual(a);
    expect(fit({ seed: 2, chains: 2, rescueChains: false, disperseStarts: false })).not.toEqual(a);
    expect(() => fit({ seed: 'one' })).toThrow(/invalid type/);
  });

  it("can't sample with a custom optimizer", () => {
    const prophet = new Prophet({ optimizer, mcmcSamples: 100 });
    expect(() => prophet.fit({ ds, y })).toThrow(/does not support MCMC/);
  });

  describe('holidays', () => {
    it('can be set', () => {
      const occurrences: ProphetHolidayOccurrence[] = [
        { start: new Date('2024-12-25').getTime() / 1000, end: new Date('2024-12-26').getTime() / 1000 },
      ];
      const holidays: Map<string, ProphetHoliday> = new Map([
        ["Christmas", { occurrences }],
      ]);
      new Prophet({ optimizer, holidays });
    });

    it('gives each day of a window its own effect', () => {
      const day = 86400;
      const start = new Date('2024-01-01').getTime() / 1000;
      const ds = Array.from({ length: 120 }, (_, i) => start + i * day);
      const launch = start + 60 * day;
      // The day before the launch is 1 higher, the launch 2 and the day after 3.
      const y = ds.map((d) => (d - launch) / day).map((t) => (Math.abs(t) <= 1 ? t + 2 : 0));
      const holidays = new Map([
        ["launch", { occurrences: [{ start: launch, end: launch + day, lowerWindow: -1, upperWindow: 1 }] }],
      ]);
      const prophet = new Prophet({ holidays, uncertaintySamples: 0 });
      prophet.fit({ ds, y });
      const effect = prophet.predict().holidays.get("launch")!.point;
      [1, 2, 3].forEach((expected, i) => expect(effect[59 + i]).toBeCloseTo(expected, 1));
      expect(effect[0]).toBe(0);
    });

    it('rejects invalid windows', () => {
      const holidays = new Map([
        ["launch", { occurrences: [{ start: 0, end: 86400, lowerWindow: 1 }] }],
      ]);
      expect(() => new Prophet({ holidays })).toThrow(/lowerWindow must be <= 0/);
    });
  });

  describe('seasonality', () => {
    it('can be set', () => {
      const dailySeasonality: ProphetSeasonalityOption = { type: "manual", enabled: false };
      const prophet = new Prophet({ optimizer, dailySeasonality });
      const seasonality: ProphetSeasonality = { period: 30.5, fourierOrder: 5 };
      prophet.addSeasonality('daily', seasonality);
    });
  });

  describe('regressors', () => {
    it('can be set', () => {
      const reg: ProphetRegressor = { mode: "additive", priorScale: 0.5, standardize: "auto" };
      const prophet = new Prophet({ optimizer });
      prophet.addRegressor('feature1', reg);
    });

    it('can be set with just name', () => {
      const prophet = new Prophet({ optimizer });
      prophet.addRegressor('feature1');
    });

    it('can be set with name using mode', () => {
      const reg: ProphetRegressor = { mode: "multiplicative" };
      const prophet = new Prophet({ optimizer });
      prophet.addRegressor('feature1', reg);
    });
  });

  describe('makeFutureDataframe', () => {
    it('can be called with horizon without history', () => {
      const prophet = new Prophet({ optimizer });
      prophet.fit({ ds, y });

      const future = prophet.makeFutureDataframe(10, {includeHistory: false});
      expect(future.ds).toHaveLength(10);

      const fullSeries = [...ds, ...future.ds];
      for (let i = 1; i < fullSeries.length; i++) {
        expect(fullSeries[i] - fullSeries[i - 1]).toBe(NINE_DAYS);
      }
    });

    it('can be called with only horizon and no options argument', () => {
      const prophet = new Prophet({ optimizer });
      prophet.fit({ ds, y });

      const future = prophet.makeFutureDataframe(10);
      expect(future.ds).toHaveLength(10 + TOTAL_LENGTH);

      for (let i = 1; i < future.ds.length; i++) {
        expect(future.ds[i] - future.ds[i - 1]).toBe(NINE_DAYS);
      }
    });

    it('can be called with horizon and empty options argument', () => {
      const prophet = new Prophet({ optimizer });
      prophet.fit({ ds, y });

      const future = prophet.makeFutureDataframe(10, {});
      expect(future.ds).toHaveLength(10 + TOTAL_LENGTH);
    });
  });
});