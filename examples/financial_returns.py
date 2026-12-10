"""Financial return calculation with zero-price days."""

import holodiv as hd


def main() -> None:
    # Simulated closing prices with one zero observation
    prices = hd.array([100, 105, 0, 110])
    previous = prices[:-1]
    returns = (prices[1:] - previous) / previous
    defined = previous.array != 0

    print("Prices:", prices.array)
    print("Daily returns where defined:", returns.array[defined])
    print("Imputed price change where the return is undefined:", returns.array[~defined])

    elevated = returns.elevate()
    print("Elevated imputation:", elevated.array[~defined])

    registry = hd.get_registry()
    # The record ID is internal. Use elevate() for reconstruction in application code.
    error = registry.retrieve(returns._error_id)
    print("Stored reduction type:", error.reduction_type)


if __name__ == "__main__":
    main()
