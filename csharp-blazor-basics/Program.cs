using csharp_blazor_basics.Components;

var builder = WebApplication.CreateBuilder(args);

// Add Blazor Server services with interactive server-side rendering
builder.Services.AddRazorComponents()
    .AddInteractiveServerComponents();

var app = builder.Build();

if (!app.Environment.IsDevelopment())
{
    app.UseExceptionHandler("/Error");
    app.UseHsts();
}

app.UseHttpsRedirection();
app.UseStaticFiles();
app.UseAntiforgery();

// Map Razor Components with interactive server render mode enabled
app.MapRazorComponents<App>()
    .AddInteractiveServerRenderMode();

app.Run();
