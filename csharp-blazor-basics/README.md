# csharp-blazor-basics

A minimal, self-contained Blazor Server app built with .NET 8, demonstrating two fundamental interactive patterns: **two-way data binding** and **event handling**.

## Prerequisites

- [.NET 8 SDK](https://dotnet.microsoft.com/download/dotnet/8.0) (8.0.x)

Verify your installation:
```bash
dotnet --version
# should print 8.x.x
```

## Running the app

```bash
cd csharp-blazor-basics
dotnet run
```

The app starts on `https://localhost:5001` (or `http://localhost:5000`). Open either URL in a browser.

For development with hot reload:
```bash
dotnet watch
```

## Building

```bash
dotnet build
```

## Project layout

```
csharp-blazor-basics/
├── csharp-blazor-basics.csproj   # SDK-style project targeting net8.0
├── Program.cs                    # App entry point; wires up Blazor Server
├── _Imports.razor                # Global @using directives for all .razor files
├── Components/
│   ├── App.razor                 # HTML shell — <head>, <body>, SignalR script tag
│   ├── Routes.razor              # <Router> component; maps URLs to pages
│   ├── Layout/
│   │   ├── MainLayout.razor      # Shared nav + main + footer shell
│   │   └── MainLayout.razor.css  # Scoped CSS for the layout
│   └── Pages/
│       ├── Home.razor            # Landing page with links to demos
│       ├── Greeting.razor        # Two-way binding demo
│       ├── Counter.razor         # Event handling demo (increment/decrement)
│       └── Todo.razor            # Event handling demo (add/remove list items)
└── wwwroot/
    └── app.css                   # Global stylesheet
```

## What each page demonstrates

### Greeting (`/greeting`) — two-way data binding

- `@bind="Name"` links an `<input>` element to a C# property in both directions.
- `@bind:event="oninput"` makes the binding react on every keystroke instead of waiting for blur.
- The rendered greeting (`Hello, <Name>!`) updates instantly with no JavaScript.

### Counter (`/counter`) — event handling

- `@onclick="Increment"` / `@onclick="Decrement"` / `@onclick="Reset"` call C# methods directly.
- State (`Count`) lives as a plain C# property; Blazor re-renders the component automatically after each event.
- A computed `StatusMessage` property shows how derived state can be expressed without extra wiring.

### To-Do List (`/todo`) — event handling + dynamic lists

- Items are stored in a `List<TodoItem>` field; Blazor iterates it with `@foreach`.
- `@onclick="() => RemoveItem(item)"` shows capturing loop variables in lambdas.
- `@onkeydown="HandleKeyDown"` listens for the Enter key to submit without clicking Add.
- Checkbox completion uses `@bind="item.Done"` — the same two-way binding pattern from the Greeting page, applied inline inside a list.
- "Clear completed" filters the list with LINQ, and Blazor reconciles only the changed DOM nodes.

## How Blazor Server works (briefly)

Blazor Server keeps the component tree on the server and communicates with the browser over a persistent SignalR (WebSocket) connection. When a C# event handler runs and changes state, Blazor diffs the virtual DOM and sends only a minimal patch to the client — no page reloads, no manual fetch calls, no hand-written JavaScript event listeners.
