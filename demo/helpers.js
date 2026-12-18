export function getSize() {
  const margin = window.innerWidth <= 768 ? 30 : 100;
  const BREAKPOINTS = {
    MOBILE: 480,
    TABLET: 768
  };
  
  const DENOMINATORS = {
    MOBILE: 2.5,    // Larger height ratio for mobile
    TABLET: 3,      // Medium height ratio for tablet
    DESKTOP: 4      // Smaller height ratio for desktop
  };
  
  const denominator = 
    window.innerWidth <= BREAKPOINTS.MOBILE ? DENOMINATORS.MOBILE :
    window.innerWidth <= BREAKPOINTS.TABLET ? DENOMINATORS.TABLET :
    DENOMINATORS.DESKTOP;
  return {
    width: Math.min(window.innerWidth - margin, 1100),
    height: window.innerHeight / denominator,
  };
}

// Wrap an async function so only one call runs at a time. A call made while
// one is running doesn't start another: only the most recent such call's
// argument is kept, and it runs once the current one finishes. The demo
// workers' fitPredict replaces the worker's onmessage, so overlapping calls
// would draw an older request's result.
export function oneAtATime(fn) {
  let running = false;
  let pending = false;
  let nextArg;
  return async (arg) => {
    nextArg = arg;
    pending = true;
    if (running) return;
    running = true;
    try {
      while (pending) {
        pending = false;
        await fn(nextArg);
      }
    } finally {
      running = false;
    }
  };
}
